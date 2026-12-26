"""Smoke tests verifying all 6 experiments execute end-to-end and satisfy P&L conservation."""

from __future__ import annotations

from pathlib import Path

import pytest

from optmm.experiments import ExperimentScale, main, run_all_experiments
from optmm.plotting import render_all_figures


def test_experiments_and_figures_smoke(tmp_path: Path) -> None:
    """Run all 6 experiments at small scale, verify JSON summary and all 6 PNG outputs."""
    scale = ExperimentScale(
        n_exp1=12,
        n_exp2=12,
        n_exp3=12,
        n_exp4_replay=8,
        n_exp4_mc=12,
        n_exp5=12,
        n_exp6=12,
    )
    res = run_all_experiments(output_dir=tmp_path, scale=scale)
    assert (tmp_path / "experiment_summary.json").exists()

    # Verify conservation error strictly tiny across Experiment 1 regimes
    for reg in ("calm", "vol_jump"):
        for pol in ("unhedged", "fixed_interval", "whalley_wilmott", "full_desk"):
            assert res["exp1"]["regimes"][reg][pol]["max_conservation_error"] < 1e-12

    # Verify Exp 5 (Shadow Delta) conservation & zero arb
    for dyn in ("sticky_delta", "sticky_strike"):
        for row in res["exp5"]["regimes"][dyn]:
            for pol in ("fixed_bs", "fixed_shadow", "ww_bs", "ww_shadow"):
                assert row["policies"][pol]["max_conservation_error"] < 1e-12
                assert row["policies"][pol]["arb_violations"] == 0.0

    # Verify Exp 6 (Calendar Book) conservation, zero single-slice & calendar arb
    assert res["exp6"]["min_calendar_var_gap"] >= 0.0
    for pol_metrics in res["exp6"]["policies"].values():
        assert pol_metrics["max_conservation_error"] < 1e-12
        assert pol_metrics["single_slice_arb_violations"] == 0.0
        assert pol_metrics["calendar_arb_violations"] == 0.0

    figs = render_all_figures(res, fig_dir=tmp_path / "figures")
    assert len(figs) == 6
    for fig_path in figs:
        assert fig_path.exists()
        assert fig_path.stat().st_size > 10_000


def test_experiments_cli_validation() -> None:
    """Installed CLI entry point rejects non-positive --n-paths and --n-replay."""
    with pytest.raises(SystemExit):
        main(["--n-paths", "0"])
    with pytest.raises(SystemExit):
        main(["--n-replay", "-5"])
