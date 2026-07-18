"""
binomial.py — Binomial Tree Option Pricing (Cox-Ross-Rubinstein)
=================================================================
Prices European AND American options using a recombining
binomial lattice. American options allow early exercise,
which Black-Scholes cannot handle.

CRR parameterization:
  u = e^(σ√Δt)     (up factor)
  d = 1/u           (down factor)
  p = (e^(rΔt) − d) / (u − d)   (risk-neutral up probability)
"""

import numpy as np


class BinomialTree:
    """
    Cox-Ross-Rubinstein binomial tree pricer.

    Advantages:
      ✓ Prices American options (early exercise)
      ✓ Converges to Black-Scholes as steps → ∞
      ✓ Intuitive lattice structure
      ✓ Fast for reasonable step counts
    """

    def __init__(self, n_steps: int = 100):
        self.n_steps = n_steps

    def price(self, S: float, K: float, r: float, T: float,
              sigma: float, option_type: str = "call",
              american: bool = False) -> float:
        """
        Price an option via backward induction on the tree.

        Args:
            S, K, r, T, sigma : standard option parameters
            option_type       : 'call' or 'put'
            american          : if True, allow early exercise

        Returns:
            Option price (float)
        """
        n  = self.n_steps
        dt = T / n

        # CRR parameters
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (np.exp(r * dt) - d) / (u - d)
        discount = np.exp(-r * dt)

        # Terminal stock prices: S * u^j * d^(n-j) for j = 0..n
        j = np.arange(n + 1)
        S_T = S * (u ** j) * (d ** (n - j))

        # Terminal payoffs
        if option_type == "call":
            values = np.maximum(S_T - K, 0.0)
        else:
            values = np.maximum(K - S_T, 0.0)

        # Backward induction
        for step in range(n - 1, -1, -1):
            # Expected discounted value
            values = discount * (p * values[1:] + (1 - p) * values[:-1])

            if american:
                # Early exercise check at each node
                j    = np.arange(step + 1)
                S_t  = S * (u ** j) * (d ** (step - j))
                if option_type == "call":
                    exercise = np.maximum(S_t - K, 0.0)
                else:
                    exercise = np.maximum(K - S_t, 0.0)
                values = np.maximum(values, exercise)

        return float(values[0])

    def american_premium(self, S: float, K: float, r: float,
                          T: float, sigma: float,
                          option_type: str = "put") -> dict:
        """
        Quantifies the early-exercise premium:
        American price − European price.

        (Most relevant for puts; American calls on
        non-dividend stocks are never exercised early.)
        """
        euro = self.price(S, K, r, T, sigma, option_type, american=False)
        amer = self.price(S, K, r, T, sigma, option_type, american=True)
        return {
            "european": euro,
            "american": amer,
            "premium" : amer - euro,
            "premium_pct": (amer - euro) / euro * 100 if euro > 0 else 0.0,
        }

    def convergence_to_bs(self, S: float, K: float, r: float,
                           T: float, sigma: float,
                           option_type: str = "call",
                           bs_price: float = None) -> dict:
        """
        Shows binomial price converging to Black-Scholes
        as the number of steps increases.
        """
        step_counts = [5, 10, 25, 50, 100, 250, 500]
        prices = []
        for n in step_counts:
            tree = BinomialTree(n_steps=n)
            prices.append(tree.price(S, K, r, T, sigma, option_type))
        return {"steps": step_counts, "prices": prices, "bs_price": bs_price}
