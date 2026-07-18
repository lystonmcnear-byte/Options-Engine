"""
black_scholes.py — Black-Scholes-Merton Analytical Model
=========================================================
Implements the closed-form Black-Scholes formula for
European call and put options, plus all five Greeks and
an implied volatility solver using Newton-Raphson.

Reference: Black & Scholes (1973), Merton (1973)
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


class BlackScholes:
    """
    Black-Scholes-Merton option pricing model.

    Assumptions:
      - European-style option (no early exercise)
      - Constant volatility over option life
      - No dividends
      - Continuous risk-free rate
      - Log-normal distribution of stock returns
      - No transaction costs or taxes
    """

    def _d1_d2(self, S: float, K: float, r: float,
               T: float, sigma: float) -> tuple:
        """
        Compute d1 and d2 — the probability factors.

        d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)
        d2 = d1 − σ√T
        """
        if T <= 0:
            return 0.0, 0.0
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
        d2 = d1 - sigma * sqrt_T
        return d1, d2

    def price(self, S: float, K: float, r: float,
              T: float, sigma: float,
              option_type: str = "call") -> float:
        """
        Black-Scholes price for a European option.

        Args:
            S           : current stock price
            K           : strike price
            r           : risk-free rate (annual, decimal)
            T           : time to expiration (years)
            sigma       : volatility (annual, decimal)
            option_type : 'call' or 'put'

        Returns:
            Option price (float)

        Formula:
            Call: S·N(d1) − K·e^(−rT)·N(d2)
            Put:  K·e^(−rT)·N(−d2) − S·N(−d1)
        """
        if T <= 0:
            # At expiration: intrinsic value only
            if option_type == "call":
                return max(S - K, 0)
            else:
                return max(K - S, 0)

        d1, d2 = self._d1_d2(S, K, r, T, sigma)
        discount = np.exp(-r * T)

        if option_type == "call":
            return S * norm.cdf(d1) - K * discount * norm.cdf(d2)
        else:
            return K * discount * norm.cdf(-d2) - S * norm.cdf(-d1)

    def greeks(self, S: float, K: float, r: float,
               T: float, sigma: float,
               option_type: str = "call") -> dict:
        """
        Compute all five first-order Greeks.

        Delta (Δ): ∂V/∂S  — sensitivity to stock price
        Gamma (Γ): ∂²V/∂S² — rate of change of delta
        Theta (Θ): ∂V/∂T  — time decay (per calendar day)
        Vega  (ν): ∂V/∂σ  — sensitivity to volatility (per 1%)
        Rho   (ρ): ∂V/∂r  — sensitivity to rate (per 1%)
        """
        if T <= 0:
            return {"delta": 0.0, "gamma": 0.0,
                    "theta": 0.0, "vega": 0.0, "rho": 0.0}

        d1, d2   = self._d1_d2(S, K, r, T, sigma)
        sqrt_T   = np.sqrt(T)
        discount = np.exp(-r * T)
        pdf_d1   = norm.pdf(d1)

        # ── Delta ─────────────────────────────────────────────
        if option_type == "call":
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1

        # ── Gamma (same for calls and puts) ───────────────────
        gamma = pdf_d1 / (S * sigma * sqrt_T)

        # ── Theta (per calendar day, not per year) ───────────
        term1 = -(S * pdf_d1 * sigma) / (2 * sqrt_T)
        if option_type == "call":
            term2 = -r * K * discount * norm.cdf(d2)
        else:
            term2 = r * K * discount * norm.cdf(-d2)
        theta = (term1 + term2) / 365  # convert to daily

        # ── Vega (per 1% change in vol) ───────────────────────
        vega = S * pdf_d1 * sqrt_T / 100  # /100 → per 1% vol

        # ── Rho (per 1% change in rate) ───────────────────────
        if option_type == "call":
            rho = K * T * discount * norm.cdf(d2)  / 100
        else:
            rho = -K * T * discount * norm.cdf(-d2) / 100

        return {
            "delta": round(delta, 6),
            "gamma": round(gamma, 6),
            "theta": round(theta, 6),
            "vega" : round(vega,  6),
            "rho"  : round(rho,   6),
        }

    def implied_vol(self, market_price: float, S: float, K: float,
                    r: float, T: float,
                    option_type: str = "call",
                    tol: float = 1e-6,
                    max_iter: int = 100) -> float:
        """
        Solve for implied volatility using Brent's method.

        Finds σ such that BS_price(σ) = market_price.
        More robust than Newton-Raphson (no derivative needed,
        guaranteed convergence on bracketed interval).
        """
        # Intrinsic value bounds check
        intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
        if market_price <= intrinsic:
            return np.nan

        def objective(sigma):
            return self.price(S, K, r, T, sigma, option_type) - market_price

        try:
            iv = brentq(objective, 1e-6, 10.0, xtol=tol, maxiter=max_iter)
            return iv
        except ValueError:
            return np.nan

    def put_call_parity(self, S: float, K: float,
                        r: float, T: float) -> float:
        """
        Verify put-call parity:
        Call − Put = S − K·e^(−rT)

        Returns the theoretical difference C − P.
        """
        return S - K * np.exp(-r * T)

    def price_surface(self, S: float, K_range: np.ndarray,
                      T_range: np.ndarray, r: float,
                      sigma: float, option_type: str = "call") -> np.ndarray:
        """
        Compute option price surface over (Strike, Time) grid.
        Returns 2D array of prices.
        """
        surface = np.zeros((len(T_range), len(K_range)))
        for i, T in enumerate(T_range):
            for j, K in enumerate(K_range):
                surface[i, j] = self.price(S, K, r, T, sigma, option_type)
        return surface
