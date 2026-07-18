"""
greeks.py — Greeks Sensitivity Analysis
========================================
Computes Greeks across ranges of spot price, volatility,
and time to build sensitivity curves and surfaces.
"""

import numpy as np
from black_scholes import BlackScholes


class GreeksAnalyzer:
    """Generates Greeks curves and surfaces for visualization."""

    def __init__(self):
        self.bs = BlackScholes()

    def greeks_vs_spot(self, K: float, r: float, T: float,
                        sigma: float, option_type: str = "call",
                        spot_range: np.ndarray = None) -> dict:
        """
        Compute all Greeks across a range of spot prices.
        Shows how sensitivities change as the option moves
        in/out of the money.
        """
        if spot_range is None:
            spot_range = np.linspace(K * 0.6, K * 1.4, 100)

        curves = {g: [] for g in ["delta", "gamma", "theta", "vega", "rho", "price"]}

        for S in spot_range:
            g = self.bs.greeks(S, K, r, T, sigma, option_type)
            curves["delta"].append(g["delta"])
            curves["gamma"].append(g["gamma"])
            curves["theta"].append(g["theta"])
            curves["vega"].append(g["vega"])
            curves["rho"].append(g["rho"])
            curves["price"].append(self.bs.price(S, K, r, T, sigma, option_type))

        curves["spot_range"] = spot_range
        return curves

    def greeks_vs_time(self, S: float, K: float, r: float,
                        sigma: float, option_type: str = "call",
                        t_range: np.ndarray = None) -> dict:
        """
        Compute Greeks as expiration approaches.
        Shows theta acceleration near expiry (theta burn).
        """
        if t_range is None:
            t_range = np.linspace(0.02, 1.0, 60)

        curves = {g: [] for g in ["delta", "gamma", "theta", "vega", "price"]}

        for T in t_range:
            g = self.bs.greeks(S, K, r, T, sigma, option_type)
            curves["delta"].append(g["delta"])
            curves["gamma"].append(g["gamma"])
            curves["theta"].append(g["theta"])
            curves["vega"].append(g["vega"])
            curves["price"].append(self.bs.price(S, K, r, T, sigma, option_type))

        curves["t_range"] = t_range
        return curves

    def delta_surface(self, K: float, r: float, sigma: float,
                       option_type: str = "call") -> dict:
        """
        Build a 3D delta surface over (spot, time) grid.
        """
        spot_range = np.linspace(K * 0.7, K * 1.3, 40)
        t_range    = np.linspace(0.02, 1.0, 40)

        surface = np.zeros((len(t_range), len(spot_range)))
        for i, T in enumerate(t_range):
            for j, S in enumerate(spot_range):
                surface[i, j] = self.bs.greeks(S, K, r, T, sigma, option_type)["delta"]

        return {"spot": spot_range, "time": t_range, "surface": surface}

    def payoff_at_expiry(self, K: float, premium: float,
                          option_type: str = "call",
                          position: str = "long",
                          spot_range: np.ndarray = None) -> dict:
        """
        P&L payoff diagram at expiration.
        """
        if spot_range is None:
            spot_range = np.linspace(K * 0.6, K * 1.4, 100)

        if option_type == "call":
            intrinsic = np.maximum(spot_range - K, 0)
        else:
            intrinsic = np.maximum(K - spot_range, 0)

        if position == "long":
            pnl = intrinsic - premium
        else:
            pnl = premium - intrinsic

        breakeven = K + premium if option_type == "call" else K - premium

        return {"spot_range": spot_range, "pnl": pnl,
                "breakeven": breakeven, "premium": premium}
