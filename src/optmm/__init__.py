"""Multi-strike options market making engine and research suite."""

from optmm.attribution import PnLAttribution
from optmm.calendar import (
    CalendarMarketConfig,
    CalendarMarketPaths,
    CalendarPolicyConfig,
    CalendarSimulationResult,
    run_calendar_simulation,
    simulate_calendar_market_paths,
)
from optmm.engine import SimulationResult, run_simulation
from optmm.estimator import (
    BayesianToxicityEstimator,
    EstimatorConfig,
    ShadowDeltaConfig,
    ShadowDeltaEstimator,
)
from optmm.flow import FlowConfig
from optmm.market import MarketConfig, MarketPaths, default_strikes, simulate_market_paths
from optmm.policies import PolicyConfig, compute_whalley_wilmott_band
from optmm.pricing import (
    ChainValuation,
    black76_price_and_greeks,
    check_chain_no_arbitrage,
    compute_quoted_smile_slope,
    count_calendar_no_arbitrage_violations,
    count_chain_no_arbitrage_violations,
    enforce_calendar_no_arbitrage,
    implied_vol_black76,
    price_full_chain,
    smile_iv,
)

__version__ = "0.1.0"

__all__ = [
    "BayesianToxicityEstimator",
    "CalendarMarketConfig",
    "CalendarMarketPaths",
    "CalendarPolicyConfig",
    "CalendarSimulationResult",
    "ChainValuation",
    "EstimatorConfig",
    "FlowConfig",
    "MarketConfig",
    "MarketPaths",
    "PnLAttribution",
    "PolicyConfig",
    "ShadowDeltaConfig",
    "ShadowDeltaEstimator",
    "SimulationResult",
    "black76_price_and_greeks",
    "check_chain_no_arbitrage",
    "compute_quoted_smile_slope",
    "compute_whalley_wilmott_band",
    "count_calendar_no_arbitrage_violations",
    "count_chain_no_arbitrage_violations",
    "default_strikes",
    "enforce_calendar_no_arbitrage",
    "implied_vol_black76",
    "price_full_chain",
    "run_calendar_simulation",
    "run_simulation",
    "simulate_calendar_market_paths",
    "simulate_market_paths",
    "smile_iv",
]
