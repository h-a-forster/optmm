"""Multi-strike options market making engine and research suite."""

from optmm.attribution import PnLAttribution
from optmm.engine import SimulationResult, run_simulation
from optmm.estimator import BayesianToxicityEstimator, EstimatorConfig
from optmm.flow import FlowConfig
from optmm.market import MarketConfig, MarketPaths, default_strikes, simulate_market_paths
from optmm.policies import PolicyConfig, compute_whalley_wilmott_band
from optmm.pricing import (
    ChainValuation,
    black76_price_and_greeks,
    check_chain_no_arbitrage,
    count_chain_no_arbitrage_violations,
    implied_vol_black76,
    price_full_chain,
    smile_iv,
)

__version__ = "0.1.0"

__all__ = [
    "BayesianToxicityEstimator",
    "ChainValuation",
    "EstimatorConfig",
    "FlowConfig",
    "MarketConfig",
    "MarketPaths",
    "PnLAttribution",
    "PolicyConfig",
    "SimulationResult",
    "black76_price_and_greeks",
    "check_chain_no_arbitrage",
    "compute_whalley_wilmott_band",
    "count_chain_no_arbitrage_violations",
    "default_strikes",
    "implied_vol_black76",
    "price_full_chain",
    "run_simulation",
    "simulate_market_paths",
    "smile_iv",
]
