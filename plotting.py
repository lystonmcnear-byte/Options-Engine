"""
plotting.py — Options Visualization
====================================
Generates a comprehensive multi-panel options analysis report.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from black_scholes import BlackScholes
from monte_carlo  import MonteCarloPricer
from binomial     import BinomialTree
from greeks       import GreeksAnalyzer

PURPLE = "#605ca8"
GREEN  = "#27ae60"
RED    = "#e74c3c"
BLUE   = "#2980b9"
ORANGE = "#e67e22"
GRAY   = "#7f8c8d"


class OptionsPlotter:
    """Builds the full 6-panel options report."""

    def __init__(self):
        self.bs       = BlackScholes()
        self.analyzer = GreeksAnalyzer()

    def full_report(self, S, K, r, T, sigma, option_type="call",
                    save_path="options_report.png"):

        fig = plt.figure(figsize=(16, 14), facecolor="#f8f9fa")
        fig.suptitle(
            f"Options Analysis — {option_type.upper()}  |  "
            f"S=${S:.0f}  K=${K:.0f}  σ={sigma*100:.0f}%  T={T:.2f}yr",
            fontsize=15, fontweight="bold", color="#2c3e50", y=0.98)

        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3,
                               top=0.93, bottom=0.06, left=0.07, right=0.96)

        # ── Panel 1: Payoff diagram ───────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        premium = self.bs.price(S, K, r, T, sigma, option_type)
        payoff  = self.analyzer.payoff_at_expiry(K, premium, option_type, "long")
        pr      = payoff["spot_range"]
        pnl     = payoff["pnl"]

        ax1.plot(pr, pnl, color=PURPLE, linewidth=2)
        ax1.fill_between(pr, pnl, 0, where=pnl >= 0, alpha=0.2, color=GREEN)
        ax1.fill_between(pr, pnl, 0, where=pnl < 0,  alpha=0.2, color=RED)
        ax1.axhline(0, color="black", linewidth=0.8)
        ax1.axvline(K, color=GRAY, linestyle=":", linewidth=1, label=f"Strike ${K:.0f}")
        ax1.axvline(payoff["breakeven"], color=ORANGE, linestyle="--",
                    linewidth=1.2, label=f"Breakeven ${payoff['breakeven']:.2f}")
        ax1.axvline(S, color=BLUE, linestyle="--", linewidth=1, label=f"Spot ${S:.0f}")
        ax1.set_title(f"P&L at Expiration (Long {option_type.title()})",
                      fontweight="bold")
        ax1.set_xlabel("Stock Price at Expiry")
        ax1.set_ylabel("Profit / Loss ($)")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor("white")

        # ── Panel 2: Greeks vs spot price ─────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        curves = self.analyzer.greeks_vs_spot(K, r, T, sigma, option_type)
        sr = curves["spot_range"]

        ax2.plot(sr, curves["delta"], color=PURPLE, linewidth=1.8, label="Delta")
        ax2.plot(sr, np.array(curves["gamma"]) * 10, color=GREEN,
                 linewidth=1.5, label="Gamma ×10")
        ax2.plot(sr, np.array(curves["vega"]) * 2, color=BLUE,
                 linewidth=1.5, label="Vega ×2")
        ax2.plot(sr, np.array(curves["theta"]) * 20, color=RED,
                 linewidth=1.5, label="Theta ×20")
        ax2.axvline(K, color=GRAY, linestyle=":", linewidth=1)
        ax2.axvline(S, color=BLUE, linestyle="--", linewidth=0.8, alpha=0.5)
        ax2.set_title("Greeks vs. Spot Price", fontweight="bold")
        ax2.set_xlabel("Spot Price")
        ax2.legend(fontsize=8, ncol=2)
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor("white")

        # ── Panel 3: Theta decay over time ────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        tc = self.analyzer.greeks_vs_time(S, K, r, sigma, option_type)
        tr = tc["t_range"]

        ax3.plot(tr * 365, tc["price"], color=PURPLE, linewidth=2)
        ax3.fill_between(tr * 365, tc["price"], alpha=0.15, color=PURPLE)
        ax3.set_title("Option Value vs. Days to Expiry (Time Decay)",
                      fontweight="bold")
        ax3.set_xlabel("Days to Expiration")
        ax3.set_ylabel("Option Price ($)")
        ax3.invert_xaxis()
        ax3.grid(True, alpha=0.3)
        ax3.set_facecolor("white")

        ax3b = ax3.twinx()
        ax3b.plot(tr * 365, tc["theta"], color=RED, linewidth=1.3,
                  linestyle="--", label="Theta")
        ax3b.set_ylabel("Theta ($/day)", color=RED)
        ax3b.tick_params(axis="y", labelcolor=RED)

        # ── Panel 4: MC convergence ───────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        bs_price = self.bs.price(S, K, r, T, sigma, option_type)
        mc = MonteCarloPricer(n_simulations=1000)
        conv = mc.convergence_analysis(S, K, r, T, sigma, option_type, bs_price)

        ax4.errorbar(conv["n_sims"], conv["prices"],
                     yerr=np.array(conv["errors"]) * 1.96,
                     fmt="o-", color=PURPLE, capsize=4,
                     linewidth=1.5, markersize=6, label="MC price ±95% CI")
        ax4.axhline(bs_price, color=GREEN, linestyle="--",
                    linewidth=1.5, label=f"Black-Scholes: ${bs_price:.3f}")
        ax4.set_xscale("log")
        ax4.set_title("Monte Carlo Convergence to Black-Scholes",
                      fontweight="bold")
        ax4.set_xlabel("# Simulations (log scale)")
        ax4.set_ylabel("Option Price ($)")
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.set_facecolor("white")

        # ── Panel 5: Binomial convergence ─────────────────────
        ax5 = fig.add_subplot(gs[2, 0])
        tree = BinomialTree()
        bconv = tree.convergence_to_bs(S, K, r, T, sigma, option_type, bs_price)

        ax5.plot(bconv["steps"], bconv["prices"], "o-", color=ORANGE,
                 linewidth=1.5, markersize=6, label="Binomial price")
        ax5.axhline(bs_price, color=GREEN, linestyle="--",
                    linewidth=1.5, label=f"Black-Scholes: ${bs_price:.3f}")
        ax5.set_xscale("log")
        ax5.set_title("Binomial Tree Convergence (CRR)", fontweight="bold")
        ax5.set_xlabel("# Tree Steps (log scale)")
        ax5.set_ylabel("Option Price ($)")
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        ax5.set_facecolor("white")

        # ── Panel 6: Sample MC paths ──────────────────────────
        ax6 = fig.add_subplot(gs[2, 1])
        mc50 = MonteCarloPricer(n_simulations=50, n_steps=100)
        paths = mc50.simulate_paths(S, r, sigma, T)
        t_axis = np.linspace(0, T * 365, paths.shape[1])

        for i in range(paths.shape[0]):
            terminal = paths[i, -1]
            if option_type == "call":
                color = GREEN if terminal > K else RED
            else:
                color = GREEN if terminal < K else RED
            ax6.plot(t_axis, paths[i], color=color, alpha=0.35, linewidth=0.7)

        ax6.axhline(K, color="black", linestyle="--", linewidth=1.3,
                    label=f"Strike ${K:.0f}")
        ax6.axhline(S, color=BLUE, linestyle=":", linewidth=1,
                    label=f"Spot ${S:.0f}")
        ax6.set_title("50 Simulated Price Paths (Green = ITM at expiry)",
                      fontweight="bold")
        ax6.set_xlabel("Days")
        ax6.set_ylabel("Stock Price ($)")
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)
        ax6.set_facecolor("white")

        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path
