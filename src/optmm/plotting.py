"""Publication-grade 300 DPI matplotlib figure generation for Experiments 1-6."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colorblind-safe, high-contrast quantitative research palette
PALETTE = {
    "unhedged": "#8C8C8C",
    "fixed_interval": "#D95F02",
    "fixed_1": "#D95F02",
    "fixed_4": "#E6AB02",
    "fixed_12": "#A6761D",
    "whalley_wilmott": "#1F78B4",
    "full_desk_no_bayes": "#7570B3",
    "full_desk": "#1B9E77",
    "btc": "#F7931A",
    "eth": "#627EEA",
}

LABELS = {
    "unhedged": "Unhedged",
    "fixed_interval": "Fixed-Interval (1-step)",
    "fixed_1": "Fixed (1-step)",
    "fixed_4": "Fixed (4-step)",
    "fixed_12": "Fixed (12-step)",
    "whalley_wilmott": "Whalley-Wilmott Band",
    "full_desk_no_bayes": "Full Desk (No Bayes)",
    "full_desk": "Full Desk (Bayes + WW)",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def plot_experiment_1(exp1: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 1: Hidden Gamma Trap — P&L distributions & exact Greek attribution (Calm vs Vol-Jump)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    policies = ["unhedged", "fixed_interval", "whalley_wilmott", "full_desk"]
    short_names = ["Unhedged", "Fixed\nInterval", "Whalley-\nWilmott", "Full Desk\n(Bayes+WW)"]

    # Top row: P&L distributions (boxplots with mean + 5% CVaR markers)
    for col, (regime, title) in enumerate(
        [("calm", "A. Calm Regime: Terminal P&L Distribution"), ("vol_jump", "B. Vol-Jump Regime: The Hidden Gamma Trap")]
    ):
        ax = axes[0, col]
        samples = [np.array(exp1["pnl_samples"][regime][p]) for p in policies]
        bp = ax.boxplot(
            samples,
            tick_labels=short_names,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            widths=0.52,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for patch, p in zip(bp["boxes"], policies, strict=True):
            patch.set_facecolor(PALETTE[p])
            patch.set_alpha(0.75)

        means = [exp1["regimes"][regime][p]["mean_pnl"] for p in policies]
        cvars = [exp1["regimes"][regime][p]["cvar05_pnl"] for p in policies]
        xs = np.arange(1, len(policies) + 1)
        ax.scatter(xs, means, color="#111111", marker="D", s=38, zorder=5, label="Mean P&L")
        ax.scatter(xs, cvars, color="#B2182B", marker="v", s=44, zorder=5, label="5% CVaR")
        ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="-")

        # Annotate Sharpe ratios cleanly above upper whisker
        y_top = max(float(np.percentile(s, 95)) for s in samples)
        y_bot = min(min(cvars), min(float(np.percentile(s, 5)) for s in samples))
        span = max(y_top - y_bot, 1.0)
        ax.set_ylim(y_bot - 0.14 * span, y_top + 0.22 * span)
        for i, p in enumerate(policies):
            sh = exp1["regimes"][regime][p]["sharpe"]
            m_val = exp1["regimes"][regime][p]["mean_pnl"]
            whisk_hi = float(np.percentile(samples[i], 95))
            ax.text(
                i + 1,
                whisk_hi + 0.04 * span,
                f"μ={m_val:+.1f}\nSR={sh:+.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#222222",
            )

        ax.set_title(title)
        ax.set_ylabel("Session P&L (USD per 100 F₀)")
        ax.legend(loc="lower right")

    # Bottom row: Exact P&L Attribution Decomposition Bars
    buckets = [
        ("spread_edge", "Spread/Edge", "#2CA02C"),
        ("gamma_pnl", "Gamma", "#D62728"),
        ("theta_pnl", "Theta", "#1F77B4"),
        ("vega_pnl", "Vega MTM", "#9467BD"),
        ("delta_pnl", "Unhedged Δ", "#FF7F0E"),
        ("hedge_tx_cost", "Hedge TxCost", "#8C564B"),
        ("higher_order", "Vanna+Volga+Res", "#7F7F7F"),
    ]
    x = np.arange(len(policies))
    width = 0.115

    for col, (regime, title) in enumerate(
        [
            ("calm", "C. Calm Regime: Exact P&L Attribution (Conservation < 1e-12)"),
            ("vol_jump", "D. Vol-Jump Regime: Exact P&L Attribution (Conservation < 1e-12)"),
        ]
    ):
        ax = axes[1, col]
        for b_idx, (b_key, b_label, b_color) in enumerate(buckets):
            vals = []
            for p in policies:
                row = exp1["regimes"][regime][p]
                if b_key == "higher_order":
                    vals.append(row["vanna_pnl"] + row["volga_pnl"] + row["higher_order_residual"])
                else:
                    vals.append(row[b_key])
            offset = (b_idx - (len(buckets) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width * 0.92, label=b_label, color=b_color, alpha=0.88)

        # Overlay exact total mean P&L markers
        totals = [exp1["regimes"][regime][p]["exact_total_pnl"] for p in policies]
        ax.scatter(x, totals, color="#111111", marker="o", s=45, zorder=6, label="Exact Total P&L")
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names)
        ax.set_ylabel("Mean P&L Component (USD)")
        ax.set_title(title)
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.30 * (y_hi - y_lo))
        if col == 0:
            ax.legend(ncol=4, fontsize=7.4, loc="upper center")

    fig.suptitle(
        f"Experiment 1: The Hidden Gamma Trap Across Calm vs. Vol-Jump Regimes (N = {exp1['n_paths']} Paths, 9 Strikes)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = fig_dir / "fig1_hidden_gamma_trap.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_experiment_2(exp2: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 2: Hedging-Band vs Transaction-Cost Pareto Frontier."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    tx_grid = np.array(exp2["tx_grid_bps"])

    # Panel A: Mean P&L vs Underlying Transaction Cost
    ax = axes[0]
    for name in ("fixed_1", "fixed_4", "fixed_12", "whalley_wilmott", "full_desk"):
        ys = [r["mean_pnl"] for r in exp2["tx_sweep"][name]]
        lw = 2.4 if name in ("whalley_wilmott", "full_desk") else 1.7
        ls = "-" if name in ("whalley_wilmott", "full_desk") else "--"
        ax.plot(tx_grid, ys, marker="o", markersize=4.5, linewidth=lw, linestyle=ls, color=PALETTE[name], label=LABELS[name])
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_title("A. Mean P&L vs. Underlying Hedge Tx Cost")
    ax.set_xlabel("Underlying Hedge Transaction Cost (bps)")
    ax.set_ylabel("Mean Session P&L (USD)")
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel B: Hedge Tx Cost Drag (USD) vs Tx Cost bps
    ax = axes[1]
    for name in ("fixed_1", "fixed_4", "whalley_wilmott", "full_desk"):
        ys = [-r["hedge_tx_cost"] for r in exp2["tx_sweep"][name]]
        lw = 2.4 if name in ("whalley_wilmott", "full_desk") else 1.7
        ax.plot(tx_grid, ys, marker="s", markersize=4.5, linewidth=lw, color=PALETTE[name], label=LABELS[name])
    ax.set_title("B. Hedge Transaction Cost Drag")
    ax.set_xlabel("Underlying Hedge Transaction Cost (bps)")
    ax.set_ylabel("Mean Hedge Tx Cost Paid (USD)")
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel C: Pure Delta-Hedging Cost vs. Tracking-Error Pareto Frontier at 4 bps
    ax = axes[2]
    fx_std = [r["std_hedge_pnl"] for r in exp2["pareto_fixed"]]
    fx_mean = [r["mean_hedge_pnl"] for r in exp2["pareto_fixed"]]
    ww_std = [r["std_hedge_pnl"] for r in exp2["pareto_ww"]]
    ww_mean = [r["mean_hedge_pnl"] for r in exp2["pareto_ww"]]

    ax.plot(
        fx_std,
        fx_mean,
        marker="s",
        markersize=5.5,
        linewidth=2.0,
        linestyle="--",
        color=PALETTE["fixed_1"],
        label="Fixed-Interval Sweep (k = 1..32)",
    )
    ax.plot(
        ww_std,
        ww_mean,
        marker="o",
        markersize=5.5,
        linewidth=2.4,
        color=PALETTE["whalley_wilmott"],
        label="Whalley-Wilmott Band Sweep",
    )

    fd = exp2["pareto_full_desk"]
    ax.scatter(
        [fd["std_hedge_pnl"]],
        [fd["mean_hedge_pnl"]],
        marker="*",
        s=190,
        color=PALETTE["full_desk"],
        edgecolor="#111111",
        linewidth=0.7,
        zorder=6,
        label=f"Full Desk (Total σ={fd['std_pnl']:.1f})",
    )

    # Annotate selected fixed intervals cleanly with generous margin
    for r in exp2["pareto_fixed"]:
        k = int(r["param"])
        if k == 1:
            offset = (7, 2)
        elif k == 4:
            offset = (7, -10)
        elif k == 16:
            offset = (6, -11)
        elif k == 32:
            offset = (-18, 8)
        else:
            continue
        ax.annotate(
            f"k={k}",
            (r["std_hedge_pnl"], r["mean_hedge_pnl"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.0,
            color=PALETTE["fixed_1"],
        )

    all_x = fx_std + ww_std + [fd["std_hedge_pnl"]]
    all_y = fx_mean + ww_mean + [fd["mean_hedge_pnl"]]
    x_span = max(max(all_x) - min(all_x), 1.0)
    y_span = max(max(all_y) - min(all_y), 1.0)
    ax.set_xlim(max(-0.5, min(all_x) - 0.08 * x_span), max(all_x) + 0.14 * x_span)
    ax.set_ylim(min(all_y) - 0.12 * y_span, max(all_y) + 0.18 * y_span)

    ax.set_title(f"C. Hedging Tracking-Error Pareto (c_tx = {exp2['pareto_tx_bps']:.0f} bps)")
    ax.set_xlabel("Hedging Tracking Error Std(Δ + Tx) (USD)")
    ax.set_ylabel("Mean Hedging P&L (Δ + Tx) (USD)")
    ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle(
        f"Experiment 2: Whalley-Wilmott Hedging Band vs. Fixed-Interval Pareto Frontier (N = {exp2['n_paths']} Paths)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path = fig_dir / "fig2_hedging_pareto_frontier.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_experiment_3(exp3: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 3: Informed Vol-Flow Adverse Selection & Online Bayesian Defense."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    alphas = np.array(exp3["alphas"]) * 100.0  # percent
    pols = ("fixed_interval", "whalley_wilmott", "full_desk_no_bayes", "full_desk")

    # Panel A: Mean P&L vs alpha
    ax = axes[0, 0]
    for p in pols:
        ys = [r["mean_pnl"] for r in exp3["alpha_sweep"][p]]
        lw = 2.5 if p == "full_desk" else 1.8
        ls = "-" if p in ("full_desk", "whalley_wilmott") else "--"
        ax.plot(alphas, ys, marker="o", linewidth=lw, linestyle=ls, color=PALETTE[p], label=LABELS[p])
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_title("A. Mean P&L vs. Informed Vol-Flow Share (α)")
    ax.set_xlabel("Informed Vol/Jump Order Flow Share α (%)")
    ax.set_ylabel("Mean Session P&L (USD)")
    ax.legend(loc="lower left", fontsize=8.2)

    # Panel B: Sharpe Ratio vs alpha (Bayes ablation clearly visible)
    ax = axes[0, 1]
    for p in pols:
        ys = [r["sharpe"] for r in exp3["alpha_sweep"][p]]
        lw = 2.5 if p == "full_desk" else 1.8
        ls = "-" if p in ("full_desk", "whalley_wilmott") else "--"
        ax.plot(alphas, ys, marker="s", linewidth=lw, linestyle=ls, color=PALETTE[p], label=LABELS[p])
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_title("B. Risk-Adjusted Performance (Sharpe) & Bayes Ablation")
    ax.set_xlabel("Informed Vol/Jump Order Flow Share α (%)")
    ax.set_ylabel("Session Sharpe Ratio (Mean / Std)")
    ax.legend(loc="lower left", fontsize=8.2)

    # Panel C: Toxic (Informed) Fill Share vs alpha
    ax = axes[1, 0]
    for p in pols:
        ys = [r["informed_fill_share"] * 100.0 for r in exp3["alpha_sweep"][p]]
        lw = 2.5 if p == "full_desk" else 1.8
        ls = "-" if p in ("full_desk", "whalley_wilmott") else "--"
        ax.plot(alphas, ys, marker="^", linewidth=lw, linestyle=ls, color=PALETTE[p], label=LABELS[p])
    ax.set_title("C. Toxic Fill Capture Rate (% of Total Fills from Informed Flow)")
    ax.set_xlabel("Informed Vol/Jump Order Flow Share α (%)")
    ax.set_ylabel("Informed Share of Executed Fills (%)")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel D: Single-Path Online Bayesian Filter Diagnostic
    ax = axes[1, 1]
    tr = exp3["diagnostic_trace"]
    steps = np.arange(len(tr["p_stress"])) * 0.25  # hours (15-min bars)
    true_reg = np.array(tr["true_regime"])
    p_regime = np.array(tr.get("p_regime", tr["p_stress"]))
    p_toxic = np.array(tr.get("p_toxic", tr["p_stress"]))
    sp_mult = np.array(tr["spread_mult"])

    ax.fill_between(
        steps,
        0.0,
        1.0,
        where=(true_reg == 1),
        color="#FDB462",
        alpha=0.32,
        label="True Stressed Regime",
    )
    l1 = ax.plot(steps, p_regime, color="#1F78B4", linewidth=2.0, label="HMM P(Vol-Stress | r)")
    l3 = ax.plot(steps, p_toxic, color="#7570B3", linewidth=1.4, linestyle=":", label="Bayes P(Toxic Flow)")
    ax.set_ylim(-0.04, 1.25)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Session Time (Hours)")
    ax.set_ylabel("Causal Posterior Probability", color="#1F78B4")
    ax.tick_params(axis="y", labelcolor="#1F78B4")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(steps, sp_mult, color="#1B9E77", linewidth=1.6, linestyle="--", label="Spread Mult (×Ref)")
    sp_max = max(float(np.max(sp_mult)), 2.2)
    ax2.set_ylim(0.85, sp_max * 1.22)
    ax2.set_ylabel("Quoted Spread Multiplier (× Ref)", color="#1B9E77")
    ax2.tick_params(axis="y", labelcolor="#1B9E77")
    ax2.grid(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#FDB462", alpha=0.35, label="True Stress"),
        l1[0],
        l3[0],
        l2[0],
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.3)
    path_idx = int(tr.get("path_index", 0))
    ax.set_title(f"D. Dual-Channel Causal Bayesian Detection & Spread Defense (Path {path_idx})")

    fig.suptitle(
        f"Experiment 3: Informed Vol-Flow Adverse Selection & Online Bayesian Defense (N = {exp3['n_paths']} Paths)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = fig_dir / "fig3_adverse_selection_bayesian.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_experiment_4(exp4: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay & Calibrated Stress Test."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    btc = exp4["assets"]["BTC_4DEC26"]
    eth = exp4["assets"]["ETH_4DEC26"]

    # Panel A: Calibrated Real 2026-11-25 BTC & ETH Implied Volatility Smiles
    ax = axes[0, 0]
    for asset, label, color in [(btc, "BTC-4DEC26 (9d, F=$59,200)", PALETTE["btc"]), (eth, "ETH-4DEC26 (9d, F=$1,659)", PALETTE["eth"])]:
        k_arr = np.array(asset["strikes"])
        m_pct = (k_arr / asset["initial_forward"] - 1.0) * 100.0
        iv_pct = np.array(asset["init_strike_ivs"]) * 100.0
        ax.plot(m_pct, iv_pct, marker="o", linewidth=2.2, color=color, label=label)
        # Mark realized volatility observed during the 70-min live window
        ax.axhline(
            asset["realized_vol_annualized"] * 100.0,
            color=color,
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
            label=f"{asset['currency']} 70m Realized Vol ({asset['realized_vol_annualized']*100:.1f}%)",
        )
    ax.axvline(0.0, color="#444444", linewidth=0.8, linestyle="--")
    ax.set_title("A. Real Deribit 2026-11-25 Mark IV Smiles vs. Realized Vol")
    ax.set_xlabel("Strike Moneyness (K / F₀ − 1) (%)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel B: Live 70-Minute Forward & ATM IV Trajectories (06:55-08:05 UTC)
    ax = axes[0, 1]
    t_min = np.arange(len(btc["forward_path"])) * (10.0 / 60.0)
    btc_ret = (np.array(btc["forward_path"]) / btc["initial_forward"] - 1.0) * 100.0
    eth_ret = (np.array(eth["forward_path"]) / eth["initial_forward"] - 1.0) * 100.0
    l1 = ax.plot(t_min, btc_ret, color=PALETTE["btc"], linewidth=1.9, label="BTC Forward Return (%)")
    l2 = ax.plot(t_min, eth_ret, color=PALETTE["eth"], linewidth=1.9, label="ETH Forward Return (%)")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Elapsed Live Window (Minutes, 06:55–08:05 UTC)")
    ax.set_ylabel("Cumulative Forward Move (%)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(
        t_min,
        np.array(btc["atm_iv_path"]) * 100.0,
        color=PALETTE["btc"],
        linestyle="--",
        linewidth=1.3,
        alpha=0.8,
        label="BTC ATM IV (%)",
    )
    l4 = ax2.plot(
        t_min,
        np.array(eth["atm_iv_path"]) * 100.0,
        color=PALETTE["eth"],
        linestyle="--",
        linewidth=1.3,
        alpha=0.8,
        label="ETH ATM IV (%)",
    )
    ax2.set_ylabel("Mark ATM Implied Vol (%)")
    ax2.grid(False)
    y1_lo, y1_hi = ax.get_ylim()
    ax.set_ylim(y1_lo - 0.08 * (y1_hi - y1_lo), y1_hi + 0.30 * (y1_hi - y1_lo))
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(y2_lo - 0.12 * (y2_hi - y2_lo), y2_hi + 0.28 * (y2_hi - y2_lo))
    ax.legend(handles=[l1[0], l2[0], l3[0], l4[0]], loc="upper center", ncol=2, fontsize=7.4)
    ax.set_title("B. Live 70-Minute Deribit Forward & ATM IV Replay (2026-11-25)")

    # Panel C: Live 70-Minute Replay Exact P&L Attribution on BTC-4DEC26 (in bps of F0)
    ax = axes[1, 0]
    policies = ["unhedged", "fixed_interval", "whalley_wilmott", "full_desk"]
    short_names = ["Unhedged", "Fixed\nInterval", "Whalley-\nWilmott", "Full Desk\n(Bayes+WW)"]
    scale_bps = 1e4 / btc["initial_forward"]  # USD -> bps of BTC forward
    buckets = [
        ("spread_edge", "Spread/Edge", "#2CA02C"),
        ("gamma_pnl", "Gamma", "#D62728"),
        ("theta_pnl", "Theta", "#1F77B4"),
        ("vega_pnl", "Vega MTM", "#9467BD"),
        ("delta_pnl", "Unhedged Δ", "#FF7F0E"),
        ("hedge_tx_cost", "Hedge TxCost", "#8C564B"),
    ]
    x = np.arange(len(policies))
    w = 0.13
    for bi, (bk, bl, bc) in enumerate(buckets):
        vals = [btc["replay_metrics"][p][bk] * scale_bps for p in policies]
        ax.bar(x + (bi - 2.5) * w, vals, width=w * 0.92, color=bc, label=bl, alpha=0.88)
    tots = [btc["replay_metrics"][p]["exact_total_pnl"] * scale_bps for p in policies]
    ax.scatter(x, tots, color="#111111", marker="o", s=44, zorder=6, label="Exact Total P&L")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Mean 70-Min P&L (bps of BTC Forward)")
    ax.set_title("C. BTC-4DEC26 Live 70-Min Replay: Exact P&L Attribution")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi + 0.30 * (y_hi - y_lo))
    ax.legend(ncol=4, fontsize=7.3, loc="upper center")

    # Panel D: Calibrated 48-Hour Full-Session Stress MC Sharpe across BTC & ETH
    ax = axes[1, 1]
    x = np.arange(len(policies))
    w = 0.34
    btc_sr = [btc["mc_metrics"][p]["sharpe"] for p in policies]
    eth_sr = [eth["mc_metrics"][p]["sharpe"] for p in policies]
    b1 = ax.bar(x - w / 2, btc_sr, width=w, color=PALETTE["btc"], alpha=0.88, label="BTC-4DEC26 Calibrated MC")
    b2 = ax.bar(x + w / 2, eth_sr, width=w, color=PALETTE["eth"], alpha=0.88, label="ETH-4DEC26 Calibrated MC")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.04 if h >= 0 else -0.05
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + dy,
                f"{h:+.2f}",
                ha="center",
                va=va,
                fontsize=8.2,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Session Sharpe Ratio (Mean / Std)")
    ax.set_title(f"D. Deribit-Calibrated 48h Stress MC Sharpe (N = {exp4['n_mc_paths']} Paths)")
    y_min = min(min(btc_sr), min(eth_sr), 0.0)
    y_max = max(max(btc_sr), max(eth_sr), 0.5)
    ax.set_ylim(y_min - 0.35, y_max + 0.35)
    ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Experiment 4: Real Deribit 2026-11-25 BTC & ETH Smile Replay and Calibrated Stress Evaluation",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = fig_dir / "fig4_deribit_smile_replay.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_experiment_5(exp5: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 5: Sticky-Delta vs. Sticky-Strike Shadow Delta Hedging under Spot-Vol Leverage."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    rhos = np.array(exp5["rhos"], dtype=float)
    abs_rhos = -rhos  # plot 0.0 -> 0.4 -> 0.7 left-to-right for intuitive reading
    rho_labels = [f"{r:.1f}" if r != 0 else "0.0" for r in rhos]

    sd_rows = exp5["regimes"]["sticky_delta"]
    ss_rows = exp5["regimes"]["sticky_strike"]

    # Panel A: Hedging Tracking Error Std(Delta + Vega + Tx) vs rho (Fixed-Interval)
    ax = axes[0, 0]
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_bs"]["std_delta_vega_tx"] for r in ss_rows],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#D95F02",
        label="Sticky-Strike: Vanilla BS Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_shadow"]["std_delta_vega_tx"] for r in ss_rows],
        marker="s",
        linewidth=2.4,
        linestyle="-",
        color="#1B9E77",
        label="Sticky-Strike: Causal Shadow Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_bs"]["std_delta_vega_tx"] for r in sd_rows],
        marker="o",
        linewidth=2.0,
        linestyle="--",
        color="#E6AB02",
        label="Sticky-Delta: Vanilla BS Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_shadow"]["std_delta_vega_tx"] for r in sd_rows],
        marker="o",
        linewidth=2.4,
        linestyle="-",
        color="#1F78B4",
        label="Sticky-Delta: Causal Shadow Δ",
    )
    ax.set_xticks(abs_rhos)
    ax.set_xticklabels(rho_labels)
    ax.set_xlabel("Spot-Vol Correlation ρ (Leverage Effect)")
    ax.set_ylabel("Spot-Vol Tracking Error Std(Δ + Vega + Tx) (USD)")
    ax.set_title("A. Tracking Error vs. ρ: Both Regimes Converge to Orthogonal Vol Floor")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo * 0.92, y_hi * 1.12)
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel B: 5% CVaR Comparison Across Fixed-Interval & Whalley-Wilmott (Sticky-Strike)
    ax = axes[0, 1]
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_bs"]["cvar05_pnl"] for r in ss_rows],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#D95F02",
        label="Fixed-Interval: Vanilla BS Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["fixed_shadow"]["cvar05_pnl"] for r in ss_rows],
        marker="s",
        linewidth=2.4,
        linestyle="-",
        color="#1B9E77",
        label="Fixed-Interval: Causal Shadow Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["ww_bs"]["cvar05_pnl"] for r in ss_rows],
        marker="^",
        linewidth=2.0,
        linestyle="--",
        color="#7570B3",
        label="Whalley-Wilmott: Vanilla BS Δ",
    )
    ax.plot(
        abs_rhos,
        [r["policies"]["ww_shadow"]["cvar05_pnl"] for r in ss_rows],
        marker="^",
        linewidth=2.4,
        linestyle="-",
        color="#1F78B4",
        label="Whalley-Wilmott: Causal Shadow Δ",
    )
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(abs_rhos)
    ax.set_xticklabels(rho_labels)
    ax.set_xlabel("Spot-Vol Correlation ρ (Sticky-Strike Leverage)")
    ax.set_ylabel("5% Conditional Value-at-Risk (USD)")
    ax.set_title("B. Tail Risk (5% CVaR) Improvement: Fixed-Interval & WW Band")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo - 0.14 * (y_hi - y_lo), max(y_hi + 0.18 * (y_hi - y_lo), 4.0))
    ax.legend(loc="upper left", fontsize=8.0)

    # Panel C: Strictly Causal Online Estimator Convergence & Cumulative P&L (Path Diagnostic, rho=-0.7)
    ax = axes[1, 0]
    tr = exp5["diagnostic_traces"]["sticky_delta"]
    hrs = np.arange(len(tr["shadow_beta_level"])) * 0.25
    l1 = ax.plot(hrs, tr["shadow_beta_level"], color="#1F78B4", linewidth=2.0, label="Causal β_ATM (RLS)")
    l2 = ax.axhline(
        tr["true_beta_atm"],
        color="#1F78B4",
        linestyle=":",
        linewidth=1.5,
        label=f"True β_ATM ({tr['true_beta_atm']:.2f})",
    )
    l3 = ax.plot(
        hrs,
        tr["shadow_lambda_slide"],
        color="#7570B3",
        linewidth=1.7,
        linestyle="-.",
        label="Causal λ_slide (→1 Sticky-Δ)",
    )
    ax.set_xlabel("Session Time (Hours)")
    ax.set_ylabel("Causal Estimator Parameters", color="#1F78B4")
    ax.tick_params(axis="y", labelcolor="#1F78B4")
    ax.set_ylim(min(tr["true_beta_atm"] - 0.55, -2.0), 1.45)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l4 = ax2.plot(hrs, tr["cum_pnl_bs"], color="#D95F02", linewidth=1.6, linestyle="--", label="Cum. P&L (BS Δ)")
    l5 = ax2.plot(hrs, tr["cum_pnl_shadow"], color="#1B9E77", linewidth=2.1, label="Cum. P&L (Shadow Δ)")
    ax2.set_ylabel("Cumulative Path P&L (USD)", color="#1B9E77")
    ax2.tick_params(axis="y", labelcolor="#1B9E77")
    ax2.grid(False)
    y2_lo, y2_hi = ax2.get_ylim()
    ax2.set_ylim(y2_lo - 0.10 * (y2_hi - y2_lo), y2_hi + 0.28 * (y2_hi - y2_lo))
    ax.legend(handles=[l1[0], l2, l3[0], l4[0], l5[0]], loc="upper center", ncol=2, fontsize=7.3)
    ax.set_title(f"C. Causal Online Identification & Path P&L (Sticky-Δ, ρ=-0.7, Path {tr['path_index']})")

    # Panel D: Tracking-Error Reduction (%) Summary Across Regimes & Hedging Modes
    ax = axes[1, 1]
    pure_sd = exp5["pure_sticky_delta_rho0"]
    categories = [
        "Pure Sticky-Δ\n(ρ=0, b₁=-0.65,\nξᵥ=0.6)",
        "Sticky-Δ\n(ρ=-0.4)",
        "Sticky-Δ\n(ρ=-0.7)",
        "Sticky-Strike\n(ρ=-0.4)",
        "Sticky-Strike\n(ρ=-0.7)",
    ]
    fx_reds = [
        pure_sd["fixed_dvtx_red_pct"],
        sd_rows[1]["fixed_dvtx_red_pct"],
        sd_rows[2]["fixed_dvtx_red_pct"],
        ss_rows[1]["fixed_dvtx_red_pct"],
        ss_rows[2]["fixed_dvtx_red_pct"],
    ]
    ww_reds = [
        pure_sd["ww_dvtx_red_pct"],
        sd_rows[1]["ww_dvtx_red_pct"],
        sd_rows[2]["ww_dvtx_red_pct"],
        ss_rows[1]["ww_dvtx_red_pct"],
        ss_rows[2]["ww_dvtx_red_pct"],
    ]
    x = np.arange(len(categories))
    w = 0.35
    b1 = ax.bar(x - w / 2, fx_reds, width=w, color="#1B9E77", alpha=0.88, label="Fixed-Interval (1-step)")
    b2 = ax.bar(x + w / 2, ww_reds, width=w, color="#1F78B4", alpha=0.88, label="Whalley-Wilmott Band")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.5 if h >= 0 else -0.6
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + dy,
                f"{h:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.8,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.3)
    ax.set_ylabel("Std(Δ + Vega + Tx) Reduction (%)")
    ax.set_title("D. Tracking-Error Reduction vs. Vanilla Black-76 Δ (Zero Lookahead)")
    y_max = max(max(fx_reds), max(ww_reds), 10.0)
    y_min = min(min(fx_reds), min(ww_reds), 0.0)
    ax.set_ylim(y_min - 3.0, y_max + 9.0)
    ax.legend(loc="upper center", fontsize=8.2)

    fig.suptitle(
        f"Experiment 5: Sticky-Delta vs. Sticky-Strike Strictly Causal Shadow Delta Hedging (N = {exp5['n_paths']} Paths)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = fig_dir / "fig5_shadow_delta.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_experiment_6(exp6: dict[str, Any], fig_dir: Path) -> Path:
    """Figure 6: Two-Expiry Calendar Book (7d + 30d) & Cross-Expiry Gamma/Vega Hedging."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    snap = exp6["surface_snapshot"]
    strikes = np.array(snap["strikes"], dtype=float)
    m_pct = (strikes / 100.0 - 1.0) * 100.0

    # Panel A: Total Implied Variance Monotonicity w(K, T_back) >= w(K, T_front) & Implied Vol Term Structure
    ax = axes[0, 0]
    l1 = ax.plot(
        m_pct,
        np.array(snap["init_w_front"]) * 1e2,
        marker="o",
        linewidth=2.0,
        color="#D95F02",
        label=f"Front {snap['ttm_front_days']:.0f}d Init w(k,T₁)",
    )
    l2 = ax.plot(
        m_pct,
        np.array(snap["init_w_back"]) * 1e2,
        marker="s",
        linewidth=2.2,
        color="#1F78B4",
        label=f"Back {snap['ttm_back_days']:.0f}d Init w(k,T₂)",
    )
    l3 = ax.plot(
        m_pct,
        np.array(snap["peak_w_front"]) * 1e2,
        marker="o",
        linewidth=1.8,
        linestyle="--",
        color="#E7298A",
        label=f"Front {snap['ttm_front_days']:.0f}d Stress Peak",
    )
    l4 = ax.plot(
        m_pct,
        np.array(snap["peak_w_back"]) * 1e2,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#1B9E77",
        label=f"Back {snap['ttm_back_days']:.0f}d Stress Peak",
    )
    ax.fill_between(
        m_pct,
        np.array(snap["peak_w_front"]) * 1e2,
        np.array(snap["peak_w_back"]) * 1e2,
        color="#1B9E77",
        alpha=0.12,
        label="Strict Calendar Gap w₂ ≥ w₁",
    )
    total_single_arb = int(sum(p["single_slice_arb_violations"] for p in exp6["policies"].values()))
    total_cal_arb = int(sum(p["calendar_arb_violations"] for p in exp6["policies"].values()))
    total_arb = total_single_arb + total_cal_arb
    ax.set_xlabel("Strike Moneyness (K / F₀ − 1) (%)")
    ax.set_ylabel("Total Implied Variance w(k, T) = σ²T (×10⁻²)")
    ax.set_title(
        f"A. Calendar No-Arb Verified: w(k, {snap['ttm_back_days']:.0f}d) ≥ w(k, {snap['ttm_front_days']:.0f}d) ({total_arb} Violations)"
    )
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(0.0, y_hi * 1.24)
    ax.legend(handles=[l1[0], l2[0], l3[0], l4[0]], loc="upper center", ncol=2, fontsize=7.6)
    ax.text(
        0.03,
        0.06,
        f"Global min(w₂ − w₁) = {snap['min_calendar_var_gap']:.2e} ≥ 0\nSingle-slice arb = {total_single_arb}, calendar arb = {total_cal_arb}",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # Panel B: Terminal P&L Distributions & 5% CVaR Comparison
    ax = axes[0, 1]
    pol_keys = [
        "spot_delta_fixed",
        "spot_delta_ww",
        "cal_hedge_loose",
        "cal_hedge_balanced",
        "cal_hedge_tight",
        "cal_full_desk",
    ]
    pol_labels = [
        "Spot Δ\nFixed",
        "Spot Δ\nWW",
        "Cal-Hedge\nLoose",
        "Cal-Hedge\nBalanced",
        "Cal-Hedge\nTight",
        "Cal Full\nDesk",
    ]
    pol_colors = ["#D95F02", "#E6AB02", "#66A61E", "#1F78B4", "#7570B3", "#1B9E77"]
    samples = [np.array(exp6["pnl_samples"][k]) for k in pol_keys]
    bp = ax.boxplot(
        samples,
        tick_labels=pol_labels,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        widths=0.52,
        medianprops={"color": "#111111", "linewidth": 1.5},
    )
    for patch, col in zip(bp["boxes"], pol_colors, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    xs = np.arange(1, len(pol_keys) + 1)
    means = [exp6["policies"][k]["mean_pnl"] for k in pol_keys]
    cvars = [exp6["policies"][k]["cvar05_pnl"] for k in pol_keys]
    ax.scatter(xs, means, color="#111111", marker="D", s=34, zorder=5, label="Mean P&L")
    ax.scatter(xs, cvars, color="#B2182B", marker="v", s=40, zorder=5, label="5% CVaR")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    y_top = max(float(np.percentile(s, 95)) for s in samples)
    y_bot = min(min(cvars), min(float(np.percentile(s, 5)) for s in samples))
    span = max(y_top - y_bot, 1.0)
    ax.set_ylim(y_bot - 0.14 * span, y_top + 0.24 * span)
    for i, k in enumerate(pol_keys):
        sh = exp6["policies"][k]["sharpe"]
        cv = exp6["policies"][k]["cvar05_pnl"]
        wh = float(np.percentile(samples[i], 95))
        ax.text(
            i + 1,
            wh + 0.04 * span,
            f"SR={sh:+.2f}\nCV={cv:+.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#222222",
        )
    ax.set_ylabel("Session P&L (USD)")
    ax.set_title("B. 7d Front Vol-Jump Stress: Spot-Only vs. Cross-Expiry Hedging")
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: Spread-Cost vs. Tail-CVaR & Sharpe Tradeoff Frontier
    ax = axes[1, 0]
    fr = exp6["threshold_frontier"]
    costs = [-r["mean_option_hedge_spread_cost"] for r in fr]
    fr_cvar = [r["cvar05_pnl"] for r in fr]
    fr_sr = [r["sharpe"] for r in fr]

    l1 = ax.plot(costs, fr_cvar, marker="o", linewidth=2.4, color="#1F78B4", label="5% CVaR (Left Axis)")
    ax.axhline(0.0, color="#444444", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Mean Back-Month Straddle Half-Spread Cost Paid (USD)")
    ax.set_ylabel("5% CVaR (USD)", color="#1F78B4")
    ax.tick_params(axis="y", labelcolor="#1F78B4")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(costs, fr_sr, marker="s", linewidth=2.1, linestyle="--", color="#1B9E77", label="Session Sharpe (Right Axis)")
    ax2.set_ylabel("Session Sharpe Ratio", color="#1B9E77")
    ax2.tick_params(axis="y", labelcolor="#1B9E77")
    ax2.grid(False)

    # Annotate key thresholds cleanly with generous clearance from both curves
    for r in fr:
        tm = r["thresh_mult"]
        cx = -r["mean_option_hedge_spread_cost"]
        cy = r["cvar05_pnl"]
        if tm < 0:
            lbl, off = "Spot-Only", (8, -4)
        elif tm == 30.0:
            lbl, off = "30×", (-22, 8)
        elif tm == 12.0:
            lbl, off = "12×", (-26, 7)
        elif tm == 6.0:
            lbl, off = "6× (Opt)", (-32, 10)
        elif tm == 1.5:
            lbl, off = "1.5×", (6, 4)
        else:
            continue
        ax.annotate(lbl, (cx, cy), textcoords="offset points", xytext=off, fontsize=7.8, color="#1F78B4", fontweight="bold")

    c_lo, c_hi = min(fr_cvar), max(fr_cvar)
    ax.set_ylim(c_lo - 0.14 * (c_hi - c_lo), c_hi + 0.24 * (c_hi - c_lo))
    s_lo, s_hi = min(fr_sr), max(fr_sr)
    ax2.set_ylim(s_lo - 0.18 * (s_hi - s_lo), s_hi + 0.24 * (s_hi - s_lo))
    ax.set_xlim(-0.8, max(costs) * 1.18)
    ax.legend(handles=[l1[0], l2[0]], loc="lower right", fontsize=8.0)
    ax.set_title("C. Spread-Cost vs. Tail-CVaR Frontier (Threshold Sweep)")

    # Panel D: Exact P&L Attribution Decomposition (Conservation < 1e-12)
    ax = axes[1, 1]
    show_pols = ["spot_delta_fixed", "spot_delta_ww", "cal_hedge_balanced", "cal_full_desk"]
    show_lbls = ["Spot Δ\nFixed", "Spot Δ\nWW", "Cal-Hedge\nBalanced", "Cal Full\nDesk"]
    buckets = [
        ("spread_edge", "Spread/Edge", "#2CA02C"),
        ("gamma_pnl", "Gamma", "#D62728"),
        ("theta_pnl", "Theta", "#1F77B4"),
        ("vega_pnl", "Vega MTM", "#9467BD"),
        ("delta_pnl", "Delta", "#FF7F0E"),
        ("higher_order_combined", "Vanna+Volga+Res", "#7F7F7F"),
        ("mean_underlying_tx_cost", "Spot TxCost", "#8C564B"),
        ("mean_option_hedge_spread_cost", "Back Opt Cost", "#E7298A"),
    ]
    x = np.arange(len(show_pols))
    w = 0.095
    n_b = len(buckets)
    for bi, (bk, bl, bc) in enumerate(buckets):
        if bk == "higher_order_combined":
            vals = [
                exp6["policies"][p]["vanna_pnl"]
                + exp6["policies"][p]["volga_pnl"]
                + exp6["policies"][p]["higher_order_residual"]
                for p in show_pols
            ]
        else:
            vals = [exp6["policies"][p][bk] for p in show_pols]
        ax.bar(x + (bi - 0.5 * (n_b - 1)) * w, vals, width=w * 0.92, color=bc, label=bl, alpha=0.88)
    tots = [exp6["policies"][p]["exact_total_pnl"] for p in show_pols]
    ax.scatter(x, tots, color="#111111", marker="o", s=44, zorder=6, label="Exact Total P&L")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(show_lbls)
    ax.set_ylabel("Mean P&L Component (USD)")
    ax.set_title("D. Exact 2-Expiry P&L Attribution (Conservation < 1e-12)")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi + 0.34 * (y_hi - y_lo))
    ax.legend(ncol=3, fontsize=7.0, loc="upper center")

    fig.suptitle(
        f"Experiment 6: Two-Expiry Calendar Book (7d Front + 30d Back) & Cross-Expiry Gamma/Vega Hedging (N = {exp6['n_paths']} Paths)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = fig_dir / "fig6_calendar_hedging.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def render_all_figures(all_results: dict[str, Any], fig_dir: Path) -> list[Path]:
    """Render all 6 publication-grade 300 DPI figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs = [
        plot_experiment_1(all_results["exp1"], fig_dir),
        plot_experiment_2(all_results["exp2"], fig_dir),
        plot_experiment_3(all_results["exp3"], fig_dir),
        plot_experiment_4(all_results["exp4"], fig_dir),
    ]
    if "exp5" in all_results:
        figs.append(plot_experiment_5(all_results["exp5"], fig_dir))
    if "exp6" in all_results:
        figs.append(plot_experiment_6(all_results["exp6"], fig_dir))
    return figs
