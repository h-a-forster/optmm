"""CLI runner to execute Experiments 1-6 and render 300 DPI figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from optmm.experiments import ExperimentScale, run_all_experiments
from optmm.plotting import render_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run optmm Monte Carlo experiments and generate figures.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output directory for JSON and figures")
    parser.add_argument("--n-paths", type=int, default=1000, help="Number of Monte Carlo paths for Exps 1-3, 4B, 5, 6")
    parser.add_argument("--n-replay", type=int, default=500, help="Number of flow paths for Exp 4A live replay")
    args = parser.parse_args()

    scale = ExperimentScale(
        n_exp1=args.n_paths,
        n_exp2=args.n_paths,
        n_exp3=args.n_paths,
        n_exp4_replay=args.n_replay,
        n_exp4_mc=args.n_paths,
        n_exp5=args.n_paths,
        n_exp6=args.n_paths,
    )

    results = run_all_experiments(output_dir=args.output_dir, scale=scale)
    figs = render_all_figures(results, fig_dir=args.output_dir / "figures")
    print("Generated figures:")
    for p in figs:
        print(f"  - {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
