"""
monte_carlo.py — Monte Carlo Option Pricing
============================================
Prices European and exotic options via simulation
of stock price paths under risk-neutral measure.

Risk-neutral GBM:
  dS = r·S·dt + σ·S·dW  (Wiener process)

Discretized:
  S(t+dt) = S(t)·exp[(r − σ²/2)dt + σ·√dt·Z]
  where Z ~ N(0,1)
"""

import numpy as np


class MonteCarloPricer:
    """
    Monte Carlo option pricing via path simulation.

    Advantages over Black-Scholes:
      ✓ Can price path-dependent options (Asian, Barrier)
      ✓ Can incorporate stochastic volatility
      ✓ Works with any payoff structure
      ✓ Naturally produces confidence intervals

    Disadvantages:
      ✗ Slow (needs many simulations for accuracy)
      ✗ Statistical error — never exact
    """

    def __init__(self, n_simulations: int = 100_000,
                 n_steps: int = 252, seed: int = 42):
        self.n_simulations = n_simulations
        self.n_steps       = n_steps
        self.seed          = seed

    def simulate_paths(self, S: float, r: float, sigma: float,
                       T: float) -> np.ndarray:
        """
        Simulate n_simulations stock price paths.

        Uses antithetic variates variance reduction:
        pairs each random draw Z with −Z to reduce
        Monte Carlo estimation error by ~30%.

        Returns:
            paths : array of shape (n_simulations, n_steps+1)
        """
        np.random.seed(self.seed)
        dt     = T / self.n_steps
        n_half = self.n_simulations // 2

        # Standard normal random draws
        Z = np.random.standard_normal((n_half, self.n_steps))

        # Antithetic variates: mirror each draw
        Z_anti = np.concatenate([Z, -Z], axis=0)

        # GBM log-returns
        log_returns = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z_anti

        # Cumulative product to get price paths
        paths = S * np.exp(np.cumsum(log_returns, axis=1))
        paths = np.hstack([np.full((self.n_simulations, 1), S), paths])

        return paths

    def price(self, S: float, K: float, r: float, T: float,
              sigma: float, option_type: str = "call") -> dict:
        """
        Price a European option via Monte Carlo.

        Returns dict with price, std_error, and confidence interval.
        """
        paths     = self.simulate_paths(S, r, sigma, T)
        S_T       = paths[:, -1]  # terminal stock prices
        discount  = np.exp(-r * T)

        # Payoffs at expiration
        if option_type == "call":
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)

        # Discounted expected payoff
        price       = discount * payoffs.mean()
        std_error   = discount * payoffs.std() / np.sqrt(self.n_simulations)

        # 95% confidence interval
        ci_lower = price - 1.96 * std_error
        ci_upper = price + 1.96 * std_error

        return {
            "price"     : price,
            "std_error" : std_error,
            "ci_lower"  : ci_lower,
            "ci_upper"  : ci_upper,
            "paths"     : paths,
        }

    def price_asian(self, S: float, K: float, r: float,
                    T: float, sigma: float,
                    option_type: str = "call") -> dict:
        """
        Asian option — payoff based on average stock price.
        Cannot be priced analytically; requires simulation.

        Call payoff: max(avg(S) − K, 0)
        Put  payoff: max(K − avg(S), 0)
        """
        paths    = self.simulate_paths(S, r, sigma, T)
        avg_S    = paths[:, 1:].mean(axis=1)
        discount = np.exp(-r * T)

        if option_type == "call":
            payoffs = np.maximum(avg_S - K, 0)
        else:
            payoffs = np.maximum(K - avg_S, 0)

        price     = discount * payoffs.mean()
        std_error = discount * payoffs.std() / np.sqrt(self.n_simulations)

        return {"price": price, "std_error": std_error}

    def price_barrier(self, S: float, K: float, r: float,
                      T: float, sigma: float,
                      barrier: float,
                      barrier_type: str = "down-and-out",
                      option_type: str = "call") -> dict:
        """
        Barrier option — knocked out or in if price
        crosses the barrier at any point.

        barrier_type options:
          'down-and-out' : expires worthless if S < barrier
          'up-and-out'   : expires worthless if S > barrier
        """
        paths    = self.simulate_paths(S, r, sigma, T)
        S_T      = paths[:, -1]
        discount = np.exp(-r * T)

        # Determine which paths hit the barrier
        if barrier_type == "down-and-out":
            knocked = paths.min(axis=1) < barrier
        else:
            knocked = paths.max(axis=1) > barrier

        if option_type == "call":
            payoffs = np.where(knocked, 0, np.maximum(S_T - K, 0))
        else:
            payoffs = np.where(knocked, 0, np.maximum(K - S_T, 0))

        price     = discount * payoffs.mean()
        std_error = discount * payoffs.std() / np.sqrt(self.n_simulations)

        return {"price": price, "std_error": std_error,
                "pct_knocked": knocked.mean() * 100}

    def convergence_analysis(self, S: float, K: float, r: float,
                              T: float, sigma: float,
                              option_type: str = "call",
                              bs_price: float = None) -> dict:
        """
        Shows how MC price converges to true price as
        number of simulations increases.
        """
        sim_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
        prices     = []
        errors     = []

        for n in sim_counts:
            pricer = MonteCarloPricer(n_simulations=n, seed=42)
            result = pricer.price(S, K, r, T, sigma, option_type)
            prices.append(result["price"])
            errors.append(result["std_error"])

        return {
            "n_sims"  : sim_counts,
            "prices"  : prices,
            "errors"  : errors,
            "bs_price": bs_price,
        }
