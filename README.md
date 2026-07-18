# Options Pricing Engine

A Python quantitative finance engine implementing three option pricing models side-by-side — Black-Scholes (analytical), Monte Carlo simulation, and Cox-Ross-Rubinstein binomial trees — with full Greeks computation, implied volatility solving, and exotic option support.

## Features

- **3 pricing models** — Black-Scholes closed-form, Monte Carlo (100K paths, antithetic variates), CRR binomial tree
- **All 5 Greeks** — Delta, Gamma, Theta, Vega, Rho with sensitivity curves
- **Implied volatility solver** — Brent's method root-finding from market prices
- **American options** — binomial tree with early-exercise premium quantification
- **Exotic options** — Asian (average price) and Barrier (knock-out) via Monte Carlo
- **Options chain generator** — full chain with prices + Greeks across strikes
- **Convergence analysis** — shows MC and binomial converging to Black-Scholes
- **6-panel visual report** — payoff diagram, Greeks curves, theta decay, convergence charts, simulated paths

## Quick start

```bash
pip install -r requirements.txt

# Default: $150 spot, $155 strike call, 25% vol, 3 months
python options_engine.py

# Custom parameters
python options_engine.py --spot 100 --strike 95 --vol 0.40 --type put

# All flags
python options_engine.py --spot 150 --strike 155 --vol 0.25 \
    --rate 0.0525 --expiry 0.25 --type call --mc 100000 --steps 100
```

## Sample output

```
BLACK-SCHOLES PRICE:  $6.1532

GREEKS:
Delta      0.4622  (sensitivity to spot price)
Gamma      0.0212  (rate of change of delta)
Theta     -0.0499  (daily time decay, $)
Vega       0.2979  (sensitivity to 1% vol change)
Rho        0.1580  (sensitivity to 1% rate change)

MODEL COMPARISON
Black-Scholes (Analytical)  $6.1532   Exact
Monte Carlo (100,000 paths) $6.0993   ±$0.0340   -0.88%
Binomial Tree (100 steps)   $6.1654   0.20%
```

## Files

| File | Description |
|------|-------------|
| `options_engine.py` | Main CLI — chain generator, model comparison, report |
| `black_scholes.py` | Closed-form BS pricing, Greeks, IV solver, put-call parity |
| `monte_carlo.py` | Path simulation with antithetic variates; Asian & barrier options |
| `binomial.py` | CRR tree; American options with early-exercise premium |
| `greeks.py` | Greeks curves vs. spot/time; delta surface; payoff diagrams |
| `plotting.py` | 6-panel matplotlib report |

## The math

**Black-Scholes** (European call):
```
C = S·N(d₁) − K·e^(−rT)·N(d₂)
d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
d₂ = d₁ − σ√T
```

**Monte Carlo** (risk-neutral GBM):
```
S(t+Δt) = S(t)·exp[(r − σ²/2)Δt + σ√Δt·Z],  Z ~ N(0,1)
Price = e^(−rT) · E[max(S_T − K, 0)]
```

**Binomial (CRR)**:
```
u = e^(σ√Δt),  d = 1/u,  p = (e^(rΔt) − d)/(u − d)
Backward induction from terminal payoffs
```

## Resume description

> **Options Pricing Engine** | Python | [GitHub]
> Quantitative pricing engine implementing Black-Scholes, Monte Carlo (100K paths with antithetic variance reduction), and CRR binomial trees. Computes all five Greeks, solves implied volatility via Brent's method, prices American options with early-exercise premiums, and supports Asian/barrier exotics. Includes convergence analysis and a 6-panel visual report. Built with Python, NumPy, SciPy, and Matplotlib.
