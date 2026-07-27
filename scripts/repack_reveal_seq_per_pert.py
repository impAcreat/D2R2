"""Repack reveal-sequence captures into one fixed-size file per perturbation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def perturbation_key(row: torch.Tensor) -> bytes:
    return row.contiguous().numpy().tobytes()


def condition_label(row: torch.Tensor, names: list[str]) -> tuple[str, list[int]]:
    active = torch.nonzero(row > 0.5, as_tuple=False).flatten().tolist()
    if not active:
        return "control", []
    return "+".join(names[index] for index in active), active


def safe_filename(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", label).strip("_") or "condition"


def validate_payload(path: Path, payload: dict) -> None:
    if set(payload) != {"pert", "cov", "reveal_seq"}:
        raise RuntimeError(f"{path}: unexpected keys {list(payload)}")
    batch_size = payload["pert"].shape[0]
    if payload["pert"].ndim != 2:
        raise RuntimeError(f"{path}: pert shape {tuple(payload['pert'].shape)}")
    if not isinstance(payload["cov"], dict):
        raise RuntimeError(f"{path}: cov is not a dict")
    for name, value in payload["cov"].items():
        if value.shape[0] != batch_size:
            raise RuntimeError(f"{path}: cov[{name}] batch mismatch")
    if len(payload["reveal_seq"]) != 20:
        raise RuntimeError(f"{path}: expected 20 reveal groups")
    for group, indices in enumerate(payload["reveal_seq"]):
        if tuple(indices.shape) != (batch_size, 50):
            raise RuntimeError(
                f"{path}: group {group} shape {tuple(indices.shape)}"
            )


def save_atomic(payload: dict, output_path: Path) -> None:
    temporary_path = output_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--n-per-pert", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260725)
    args = parser.parse_args()

    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite existing output: {args.output}")

    before_files = sorted(args.before.glob("rank*_batch*.pt"))
    after_files = sorted(args.after.glob("rank*_batch*.pt"))
    if not before_files or len(before_files) != len(after_files):
        raise RuntimeError("Source directories have missing or mismatched files")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    perturbation_names = checkpoint["training_record"]["train_context"][
        "perturbation_uniques"
    ]

    groups: OrderedDict[bytes, dict] = OrderedDict()
    global_offset = 0
    for before_path, after_path in zip(before_files, after_files):
        before = load(before_path)
        after = load(after_path)
        validate_payload(before_path, before)
        validate_payload(after_path, after)
        if not torch.equal(before["pert"], after["pert"]):
            raise RuntimeError(f"{before_path.name}: before/after pert mismatch")
        if set(before["cov"]) != set(after["cov"]):
            raise RuntimeError(f"{before_path.name}: before/after cov keys mismatch")
        for name in before["cov"]:
            if not torch.equal(before["cov"][name], after["cov"][name]):
                raise RuntimeError(
                    f"{before_path.name}: before/after cov[{name}] mismatch"
                )

        for local_index, row in enumerate(before["pert"]):
            key = perturbation_key(row)
            if key not in groups:
                label, active = condition_label(row, perturbation_names)
                groups[key] = {
                    "pert": row.clone(),
                    "label": label,
                    "active_indices": active,
                    "source_indices": [],
                }
            groups[key]["source_indices"].append(global_offset + local_index)
        global_offset += before["pert"].shape[0]

    if len(groups) != 47:
        raise RuntimeError(f"Expected 47 perturbations, found {len(groups)}")

    selected_global_to_key: dict[int, bytes] = {}
    manifest_conditions = []
    conditions_sorted = sorted(groups.items(), key=lambda item: item[1]["label"])
    for condition_number, (key, group) in enumerate(conditions_sorted):
        source_indices = group["source_indices"]
        if len(source_indices) < args.n_per_pert:
            raise RuntimeError(
                f"{group['label']}: only {len(source_indices)} source rows"
            )
        condition_seed = int.from_bytes(
            hashlib.sha256(
                f"{args.seed}:{group['label']}".encode("utf-8")
            ).digest()[:8],
            byteorder="little",
        )
        generator = torch.Generator().manual_seed(condition_seed)
        chosen_offsets = torch.randperm(
            len(source_indices), generator=generator
        )[: args.n_per_pert].tolist()
        selected_indices = sorted(source_indices[offset] for offset in chosen_offsets)
        for global_index in selected_indices:
            selected_global_to_key[global_index] = key

        filename = (
            f"{condition_number:02d}__{safe_filename(group['label'])}.pt"
        )
        group["filename"] = filename
        group["selected_indices"] = selected_indices
        manifest_conditions.append(
            {
                "condition_number": condition_number,
                "label": group["label"],
                "active_perturbation_indices": group["active_indices"],
                "source_rows": len(source_indices),
                "selected_rows": len(selected_indices),
                "filename": filename,
                "selected_global_indices": selected_indices,
            }
        )

    collected = {
        "before": defaultdict(lambda: {"pert": [], "cov": defaultdict(list), "reveal_seq": [[] for _ in range(20)]}),
        "after": defaultdict(lambda: {"pert": [], "cov": defaultdict(list), "reveal_seq": [[] for _ in range(20)]}),
    }
    global_offset = 0
    for before_path, after_path in zip(before_files, after_files):
        before = load(before_path)
        after = load(after_path)
        batch_size = before["pert"].shape[0]
        selected_by_key: dict[bytes, list[int]] = defaultdict(list)
        for local_index in range(batch_size):
            key = selected_global_to_key.get(global_offset + local_index)
            if key is not None:
                selected_by_key[key].append(local_index)

        for key, local_indices_list in selected_by_key.items():
            local_indices = torch.tensor(local_indices_list, dtype=torch.long)
            for variant_name, payload in (("before", before), ("after", after)):
                target = collected[variant_name][key]
                target["pert"].append(payload["pert"].index_select(0, local_indices))
                for covariate_name, value in payload["cov"].items():
                    target["cov"][covariate_name].append(
                        value.index_select(0, local_indices)
                    )
                for group_index, value in enumerate(payload["reveal_seq"]):
                    target["reveal_seq"][group_index].append(
                        value.index_select(0, local_indices)
                    )
        global_offset += batch_size

    before_output = args.output / "before_rl_raw"
    after_output = args.output / "after_rl_blend_a0p10"
    before_output.mkdir(parents=True)
    after_output.mkdir(parents=True)

    expected_positions = torch.arange(1000).expand(args.n_per_pert, -1)
    for key, group in conditions_sorted:
        built = {}
        for variant_name in ("before", "after"):
            source = collected[variant_name][key]
            payload = {
                "pert": torch.cat(source["pert"], dim=0),
                "cov": {
                    name: torch.cat(values, dim=0)
                    for name, values in source["cov"].items()
                },
                "reveal_seq": [
                    torch.cat(values, dim=0) for values in source["reveal_seq"]
                ],
            }
            validate_payload(Path(group["filename"]), payload)
            if payload["pert"].shape[0] != args.n_per_pert:
                raise RuntimeError(
                    f"{group['label']}: selected {payload['pert'].shape[0]} rows"
                )
            if torch.unique(payload["pert"], dim=0).shape[0] != 1:
                raise RuntimeError(f"{group['label']}: output mixes perturbations")
            full_order = torch.cat(payload["reveal_seq"], dim=1)
            if not torch.equal(
                torch.sort(full_order, dim=1).values, expected_positions
            ):
                raise RuntimeError(
                    f"{group['label']}: reveal positions are not permutations"
                )
            built[variant_name] = payload

        if not torch.equal(built["before"]["pert"], built["after"]["pert"]):
            raise RuntimeError(f"{group['label']}: paired perturbations mismatch")
        for name in built["before"]["cov"]:
            if not torch.equal(
                built["before"]["cov"][name], built["after"]["cov"][name]
            ):
                raise RuntimeError(
                    f"{group['label']}: paired covariates mismatch"
                )

        save_atomic(built["before"], before_output / group["filename"])
        save_atomic(built["after"], after_output / group["filename"])

    manifest = {
        "format_version": 1,
        "selection_seed": args.seed,
        "n_per_perturbation": args.n_per_pert,
        "n_perturbations": len(groups),
        "source_before": str(args.before),
        "source_after": str(args.after),
        "source_checkpoint_for_perturbation_names": str(args.checkpoint),
        "conditions": manifest_conditions,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"REPACK_VALID output={args.output} perturbations={len(groups)} "
        f"rows_per_perturbation={args.n_per_pert} "
        f"rows_per_variant={len(groups) * args.n_per_pert}"
    )


if __name__ == "__main__":
    main()
