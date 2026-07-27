"""Paired perturbation-level bootstrap confidence intervals for ordering runs."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = {
    "pearson_delta": ("delta", "pearson", False),
    "rmse_average": ("average", "rmse", True),
    "cosine_pca_average": ("pca_average", "cosine", False),
    "cosine_logfc": ("logfc", "cosine", False),
    "cosine_rank_logfc": ("rank:logfc", "cosine", True),
}


def load_metric_frame(path: str) -> pd.DataFrame:
    with open(path, "rb") as handle:
        evaluation = pickle.load(handle)
    columns = {}
    for name, (aggregation, metric, lower_is_better) in METRICS.items():
        if aggregation.startswith("rank:"):
            source = evaluation.rank_evals[aggregation.split(":", 1)[1]][metric]
            frame = source.rename(columns={"rank": name})[["cov_pert", name]]
        else:
            source = evaluation.evals[aggregation][metric]
            frame = source.rename(columns={"metric": name})[["cov_pert", name]]
        if frame["cov_pert"].duplicated().any():
            raise ValueError(f"Duplicate conditions in {path} for {name}")
        columns[name] = (frame.set_index("cov_pert")[name], lower_is_better)

    result = pd.concat({name: series for name, (series, _) in columns.items()}, axis=1)
    if result.isna().any().any():
        raise ValueError(f"Missing aligned metric values in {path}")
    return result.sort_index()


def interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(values, [0.025, 0.5, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("NAME", "EVAL_PKL"),
        required=True,
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    frames = {name: load_metric_frame(path) for name, path in args.run}
    if args.reference not in frames:
        raise ValueError(f"Unknown reference run: {args.reference}")
    common = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    if not common:
        raise ValueError("No shared perturbation conditions")
    frames = {name: frame.loc[common] for name, frame in frames.items()}

    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(common), size=(args.samples, len(common)))
    payload = {
        "bootstrap_unit": "held-out perturbation condition",
        "conditions": len(common),
        "samples": args.samples,
        "seed": args.seed,
        "reference": args.reference,
        "runs": {},
        "paired_differences_vs_reference": {},
    }

    reference = frames[args.reference]
    for run_name, frame in frames.items():
        payload["runs"][run_name] = {}
        payload["paired_differences_vs_reference"][run_name] = {}
        for metric_name, (_, _, lower_is_better) in METRICS.items():
            values = frame[metric_name].to_numpy(dtype=float)
            boot_means = values[indices].mean(axis=1)
            payload["runs"][run_name][metric_name] = {
                "mean": float(values.mean()),
                "ci95": interval(boot_means),
            }

            raw_delta = values - reference[metric_name].to_numpy(dtype=float)
            oriented_delta = -raw_delta if lower_is_better else raw_delta
            boot_delta = oriented_delta[indices].mean(axis=1)
            payload["paired_differences_vs_reference"][run_name][metric_name] = {
                "positive_means_better": True,
                "mean": float(oriented_delta.mean()),
                "ci95": interval(boot_delta),
                "bootstrap_two_sided_p": float(
                    min(1.0, 2.0 * min((boot_delta <= 0).mean(), (boot_delta >= 0).mean()))
                ),
            }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"saved={output} runs={len(frames)} conditions={len(common)}")


if __name__ == "__main__":
    main()
