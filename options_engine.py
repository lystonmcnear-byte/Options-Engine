"""
============================================================
OPTIONS PRICING ENGINE
============================================================
Implements three option pricing models side-by-side:
  1. Black-Scholes (analytical closed-form)
  2. Monte Carlo simulation
  3. Binomial tree (Cox-Ross-Rubinstein)

Computes all Greeks:
  Delta, Gamma, Theta, Vega, Rho

Features:
  - Price comparison across all three models
  - Interactive Greeks surface plots (3D)
  - Implied volatility solver (Newton-Raphson)
  - P&L payoff diagrams at expiration
  - Volatility smile visualization
  - Options chain generator

Usage:
  python options_engine.py
  python options_engine.py --spot 150 --strike 155 --vol 0.25
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
from scipy.stats import norm
from scipy.optimize import brentq
import argparse
import warnings
warnings.filterwarnings("ignore")

from black_scholes import BlackScholes
from monte_carlo  import MonteCarloPricer
from binomial     import BinomialTree
from greeks       import GreeksAnalyzer
from plotting     import OptionsPlotter


# ============================================================
# OPTIONS CHAIN GENERATOR
# ============================================================
def generate_options_chain(spot: float, vol: float, r: float,
                            T: float, strikes: np.ndarray) -> pd.DataFrame:
    """
    Generate a full options chain with prices and Greeks
    for a range of strike prices.
    """
    rows = []
    bs   = BlackScholes()

    for K in strikes:
        moneyness = spot / K

        # Call
        call_price  = bs.price(spot, K, r, T, vol, "call")
        call_greeks = bs.greeks(spot, K, r, T, vol, "call")
        call_iv     = vol  # by construction

        # Put
        put_price   = bs.price(spot, K, r, T, vol, "put")
        put_greeks  = bs.greeks(spot, K, r, T, vol, "put")

        # Moneyness label
        if moneyness > 1.02:   label = "ITM"
        elif moneyness < 0.98: label = "OTM"
        else:                   label = "ATM"

        rows.append({
            "Strike"      : K,
            "Moneyness"   : label,
            "Call Price"  : round(call_price, 2),
            "Call Delta"  : round(call_greeks["delta"], 4),
            "Call Gamma"  : round(call_greeks["gamma"], 4),
            "Call Theta"  : round(call_greeks["theta"], 4),
            "Call Vega"   : round(call_greeks["vega"],  4),
            "Put Price"   : round(put_price,  2),
            "Put Delta"   : round(put_greeks["delta"],  4),
            "Put Gamma"   : round(put_greeks["gamma"],  4),
            "Put Theta"   : round(put_greeks["theta"],  4),
            "Put Vega"    : round(put_greeks["vega"],   4),
        })

    return pd.DataFrame(rows)


# ============================================================
# MODEL COMPARISON
# ============================================================
def compare_models(spot: float, strike: float, r: float,
                   T: float, vol: float,
                   option_type: str = "call",
                   n_mc: int = 100_000,
                   n_steps: int = 100) -> pd.DataFrame:
    """
    Prices the same option with all three models and
    returns a comparison DataFrame.
    """
    bs_model  = BlackScholes()
    mc_model  = MonteCarloPricer(n_simulations=n_mc)
    bin_model = BinomialTree(n_steps=n_steps)

    bs_price  = bs_model.price(spot, strike, r, T, vol, option_type)
    mc_result = mc_model.price(spot, strike, r, T, vol, option_type)
    bin_price = bin_model.price(spot, strike, r, T, vol, option_type)

    rows = [
        {
            "Model"       : "Black-Scholes (Analytical)",
            "Price"       : f"${bs_price:.4f}",
            "Std Error"   : "Exact",
            "Diff from BS": "0.00%",
            "Speed"       : "Instant",
            "Notes"       : "Assumes constant vol, no dividends",
        },
        {
            "Model"       : f"Monte Carlo ({n_mc:,} paths)",
            "Price"       : f"${mc_result['price']:.4f}",
            "Std Error"   : f"±${mc_result['std_error']:.4f}",
            "Diff from BS": f"{(mc_result['price']-bs_price)/bs_price*100:.2f}%",
            "Speed"       : "Slow",
            "Notes"       : "Flexible — handles any payoff structure",
        },
        {
            "Model"       : f"Binomial Tree ({n_steps} steps)",
            "Price"       : f"${bin_price:.4f}",
            "Std Error"   : "Converges to BS",
            "Diff from BS": f"{(bin_price-bs_price)/bs_price*100:.2f}%",
            "Speed"       : "Fast",
            "Notes"       : "Can price American options (early exercise)",
        },
    ]

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Options Pricing Engine")
    parser.add_argument("--spot",   type=float, default=150.0,  help="Current stock price")
    parser.add_argument("--strike", type=float, default=155.0,  help="Option strike price")
    parser.add_argument("--vol",    type=float, default=0.25,   help="Implied volatility (decimal)")
    parser.add_argument("--rate",   type=float, default=0.0525, help="Risk-free rate (decimal)")
    parser.add_argument("--expiry", type=float, default=0.25,   help="Time to expiry (years)")
    parser.add_argument("--type",   default="call", choices=["call","put"], help="Option type")
    parser.add_argument("--mc",     type=int,   default=100000, help="Monte Carlo simulations")
    parser.add_argument("--steps",  type=int,   default=100,    help="Binomial tree steps")
    args = parser.parse_args()

    S  = args.spot
    K  = args.strike
    r  = args.rate
    T  = args.expiry
    vol= args.vol
    opt= args.type

    print(f"\n{'='*65}")
    print(f"  OPTIONS PRICING ENGINE")
    print(f"{'='*65}")
    print(f"  Spot:    ${S:.2f}  |  Strike: ${K:.2f}  |  Type: {opt.upper()}")
    print(f"  Vol:     {vol*100:.1f}%   |  Rate:   {r*100:.2f}%  |  Expiry: {T:.2f}yr")
    print(f"{'='*65}\n")

    # ── Black-Scholes price & Greeks ────────────────────────
    bs = BlackScholes()
    bs_price  = bs.price(S, K, r, T, vol, opt)
    greeks    = bs.greeks(S, K, r, T, vol, opt)

    print(f"  BLACK-SCHOLES PRICE:  ${bs_price:.4f}")
    print(f"\n  GREEKS:")
    print(f"  {'Delta':<12} {greeks['delta']:>8.4f}  (sensitivity to spot price)")
    print(f"  {'Gamma':<12} {greeks['gamma']:>8.4f}  (rate of change of delta)")
    print(f"  {'Theta':<12} {greeks['theta']:>8.4f}  (daily time decay, $)")
    print(f"  {'Vega':<12}  {greeks['vega']:>8.4f}  (sensitivity to 1% vol change)")
    print(f"  {'Rho':<12}  {greeks['rho']:>8.4f}  (sensitivity to 1% rate change)")

    # ── Model comparison ─────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  MODEL COMPARISON")
    print(f"{'─'*65}")
    comp = compare_models(S, K, r, T, vol, opt, args.mc, args.steps)
    print(comp.to_string(index=False))

    # ── Implied volatility solver ─────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  IMPLIED VOLATILITY SOLVER (Newton-Raphson)")
    print(f"{'─'*65}")
    bs_iv = BlackScholes()
    iv = bs_iv.implied_vol(bs_price, S, K, r, T, opt)
    print(f"  Market price:      ${bs_price:.4f}")
    print(f"  Solved IV:          {iv*100:.2f}%  (should equal input vol: {vol*100:.1f}%)")

    # ── Options chain ─────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  OPTIONS CHAIN  (Spot = ${S:.2f}, T = {T:.2f}yr)")
    print(f"{'─'*65}")
    strikes = np.arange(S * 0.85, S * 1.15, S * 0.025)
    chain   = generate_options_chain(S, vol, r, T, strikes)
    print(chain.to_string(index=False))

    # ── Plots ─────────────────────────────────────────────────
    print(f"\n{'─'*65}")
    print(f"  GENERATING CHARTS...")
    print(f"{'─'*65}")
    plotter = OptionsPlotter()
    plotter.full_report(S, K, r, T, vol, opt, save_path="options_report.png")
    print(f"  ✅ Report saved: options_report.png")

    print(f"\n✅ Analysis complete!")


if __name__ == "__main__":
    main()
