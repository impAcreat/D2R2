"""Validate reveal-sequence capture files without performing sequence analysis."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def validate_directory(path: Path) -> tuple[list[Path], int]:
    files = sorted(path.glob("rank*_batch*.pt"))
    if not files:
        raise RuntimeError(f"No reveal-sequence files found in {path}")
    if list(path.glob("*.tmp")):
        raise RuntimeError(f"Temporary files remain in {path}")

    total_rows = 0
    expected_positions = torch.arange(1000)
    for file_path in files:
        payload = torch.load(file_path, map_location="cpu", weights_only=False)
        if set(payload) != {"pert", "cov", "reveal_seq"}:
            raise RuntimeError(f"{file_path}: unexpected keys {list(payload)}")

        perturbation = payload["pert"]
        covariates = payload["cov"]
        reveal_seq = payload["reveal_seq"]
        if perturbation.ndim != 2:
            raise RuntimeError(f"{file_path}: pert shape is {tuple(perturbation.shape)}")
        batch_size = perturbation.shape[0]
        if not isinstance(covariates, dict):
            raise RuntimeError(f"{file_path}: cov is not a dict")
        for key, value in covariates.items():
            if value.shape[0] != batch_size:
                raise RuntimeError(
                    f"{file_path}: cov[{key}] batch {value.shape[0]} != {batch_size}"
                )
        if len(reveal_seq) != 20:
            raise RuntimeError(f"{file_path}: reveal steps {len(reveal_seq)} != 20")
        for step, indices in enumerate(reveal_seq):
            if tuple(indices.shape) != (batch_size, 50):
                raise RuntimeError(
                    f"{file_path}: step {step} shape {tuple(indices.shape)}"
                )

        full_order = torch.cat(reveal_seq, dim=1)
        if not torch.equal(torch.sort(full_order, dim=1).values, expected_positions.expand(batch_size, -1)):
            raise RuntimeError(f"{file_path}: reveal positions are not permutations")
        total_rows += batch_size

    print(f"VALID directory={path} files={len(files)} rows={total_rows}")
    return files, total_rows


def validate_pair(before: Path, after: Path) -> None:
    before_files, before_rows = validate_directory(before)
    after_files, after_rows = validate_directory(after)
    if len(before_files) != len(after_files) or before_rows != after_rows:
        raise RuntimeError("RL-before and RL-after capture sizes differ")

    for before_file, after_file in zip(before_files, after_files):
        before_payload = torch.load(before_file, map_location="cpu", weights_only=False)
        after_payload = torch.load(after_file, map_location="cpu", weights_only=False)
        if not torch.equal(before_payload["pert"], after_payload["pert"]):
            raise RuntimeError(f"Perturbations differ: {before_file.name}")
        before_cov = before_payload["cov"]
        after_cov = after_payload["cov"]
        if set(before_cov) != set(after_cov):
            raise RuntimeError(f"Covariate keys differ: {before_file.name}")
        for key in before_cov:
            if not torch.equal(before_cov[key], after_cov[key]):
                raise RuntimeError(f"Covariates differ: {before_file.name} key={key}")

    print(
        f"PAIR_VALID files={len(before_files)} rows={before_rows} "
        "perturbations_and_covariates_match=true"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    args = parser.parse_args()
    if args.after is None:
        validate_directory(args.before)
    else:
        validate_pair(args.before, args.after)


if __name__ == "__main__":
    main()
