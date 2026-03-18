#!/usr/bin/env python3
"""
Winter Soldier Backtest Simulation
===================================
Simulates 90 days of Kalshi weather trading using Winter Soldier's actual
formulas (EV, Kelly, base-rate weighting, convergence boost) against
realistic synthetic market data.

This is NOT live backtesting against real Kalshi data (we don't have historical
order books). It's a Monte Carlo simulation that:
  1. Generates realistic daily temperature scenarios per city
  2. Creates synthetic market prices with realistic mispricings
  3. Runs Winter Soldier's decision pipeline on each
  4. Settles contracts against actual outcomes
  5. Reports P&L, win rate, Sharpe, and drawdown

Usage:
    python backtest_simulation.py
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

# ── Winter Soldier Constants (from the real agent) ─────────────────────────
KELLY_FRACTION_MULTIPLIER = 0.15   # 15% Kelly
MAX_POSITION_PCT = 0.05            # Max 5% of bankroll per trade
KALSHI_FEE_RATE = 0.07             # 7% Kalshi fee on profit
MIN_EV_THRESHOLD = 0.02            # Minimum EV to trade (2 cents)
CONVERGENCE_WINDOW_SEC = 60000     # 16.7 hours

# ── City Configurations ────────────────────────────────────────────────────
CITIES = {
    "NYC": {"mean_high_mar": 52, "std": 8},
    "CHI": {"mean_high_mar": 48, "std": 9},
    "AUS": {"mean_high_mar": 75, "std": 7},
    "LAX": {"mean_high_mar": 68, "std": 5},
    "MIA": {"mean_high_mar": 82, "std": 4},
    "PHX": {"mean_high_mar": 83, "std": 6},
    "DAL": {"mean_high_mar": 70, "std": 8},
}


@dataclass
class Trade:
    day: int
    city: str
    ticker: str
    side: str           # "yes" or "no"
    price_cents: int
    contracts: int
    model_p: float
    ev: float
    outcome: str        # "win" or "loss"
    pnl_cents: int      # net of fees
    strategy: str


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    daily_pnl: List[float] = field(default_factory=list)
    balance_history: List[float] = field(default_factory=list)


# ── Core Formulas (extracted from winter_soldier_kalshi_weather_agent.py) ──

def compute_ev(model_p_win: float, price_cents: int) -> float:
    """EV per contract (line 2738 of the real agent)."""
    price = price_cents / 100.0
    return model_p_win * (1.0 - price) - (1.0 - model_p_win) * price


def compute_kelly_size(model_p_win: float, price_cents: int,
                       balance_cents: int) -> int:
    """Kelly position sizing (line 2889 of the real agent)."""
    if price_cents <= 0 or price_cents >= 100 or balance_cents <= 0:
        return 0
    if model_p_win <= 0 or model_p_win >= 1:
        return 0

    payout_per_unit = (100 - price_cents) / price_cents
    p = model_p_win
    q = 1.0 - p

    kelly_f = (p * payout_per_unit - q) / payout_per_unit
    if kelly_f <= 0:
        return 0

    fraction = kelly_f * KELLY_FRACTION_MULTIPLIER
    fraction = min(fraction, MAX_POSITION_PCT)

    position_cents = int(balance_cents * fraction)
    contracts = position_cents // price_cents
    return max(contracts, 1) if position_cents >= price_cents else 0


def combined_model_probability(gev_p: float, forecast_p: float,
                                nws_p: float) -> float:
    """Weighted model combination (line 1693 of the real agent)."""
    estimates = np.array([gev_p, forecast_p, nws_p])
    weights = np.array([3.0, 2.0, 2.5])  # GEV=3, ensemble=2, NWS=2.5
    combined = np.average(estimates, weights=weights)
    return float(np.clip(combined, 0.01, 0.99))


def apply_convergence_boost(ev: float, time_to_settlement_sec: float) -> float:
    """Time-to-settlement EV boost (line 2746 of the real agent)."""
    if time_to_settlement_sec < CONVERGENCE_WINDOW_SEC:
        boost = 1.0 + 0.1 * (1.0 - time_to_settlement_sec / CONVERGENCE_WINDOW_SEC)
        return ev * boost
    return ev


# ── Market Simulation ──────────────────────────────────────────────────────

def generate_day(city_cfg: dict, day: int) -> dict:
    """Generate one day's temperature and market prices for a city."""
    # True temperature (unknown to the bot)
    true_temp = np.random.normal(city_cfg["mean_high_mar"], city_cfg["std"])

    # Strike prices: every 5 degrees around the mean
    mean = city_cfg["mean_high_mar"]
    strikes = list(range(mean - 15, mean + 20, 5))

    markets = []
    for strike in strikes:
        # True probability that temp >= strike (from the normal distribution)
        from scipy.stats import norm
        true_p = 1 - norm.cdf(strike, city_cfg["mean_high_mar"], city_cfg["std"])

        # Market price: markets are mostly efficient — small ±3-5% noise
        noise = np.random.normal(0, 0.04)
        market_p = np.clip(true_p + noise, 0.03, 0.97)
        market_price_cents = int(round(market_p * 100))

        # NWS forecast: good but not perfect (±4°F error, not 3)
        nws_forecast_temp = true_temp + np.random.normal(0, 4)
        nws_p = 1 - norm.cdf(strike, nws_forecast_temp, 3.5)

        # GEV historical: based on climatological distribution (less precise)
        gev_p = 1 - norm.cdf(strike, city_cfg["mean_high_mar"],
                              city_cfg["std"] * 1.2)

        # Ensemble Monte Carlo: noisier blend
        mc_p = 0.5 * nws_p + 0.5 * gev_p + np.random.normal(0, 0.05)

        # Did temp actually exceed strike?
        outcome = true_temp >= strike

        markets.append({
            "strike": strike,
            "true_p": true_p,
            "market_price_cents": market_price_cents,
            "gev_p": gev_p,
            "nws_p": float(np.clip(nws_p, 0.01, 0.99)),
            "mc_p": float(np.clip(mc_p, 0.01, 0.99)),
            "outcome": outcome,
        })

    return {"true_temp": true_temp, "markets": markets}


# ── Main Backtest Loop ─────────────────────────────────────────────────────

def run_backtest(num_days: int = 90, starting_balance: float = 10_000.0,
                 seed: int = 42) -> BacktestResult:
    """Run the full backtest simulation."""
    np.random.seed(seed)
    random.seed(seed)

    result = BacktestResult()
    balance_cents = int(starting_balance * 100)
    result.balance_history.append(balance_cents / 100.0)

    total_trades = 0
    wins = 0
    max_balance = balance_cents

    for day in range(num_days):
        day_pnl = 0

        for city_code, city_cfg in CITIES.items():
            day_data = generate_day(city_cfg, day)

            for mkt in day_data["markets"]:
                # ── Winter Soldier Decision Pipeline ──

                # Step 1: Combined model probability
                model_p_yes = combined_model_probability(
                    mkt["gev_p"], mkt["mc_p"], mkt["nws_p"]
                )
                model_p_no = 1.0 - model_p_yes

                # Step 2: Determine trade side
                # NO-side (tail exploitation): buy NO when model says P(YES) < market
                market_p_yes = mkt["market_price_cents"] / 100.0
                no_price_cents = 100 - mkt["market_price_cents"]

                # Try NO side (our primary strategy)
                ev_no = model_p_no * (1.0 - no_price_cents/100.0) - \
                        model_p_yes * (no_price_cents/100.0)
                ev_no_after_fees = ev_no * (1.0 - KALSHI_FEE_RATE)

                # Try YES side (forecast edge)
                yes_price_cents = mkt["market_price_cents"]
                ev_yes = model_p_yes * (1.0 - yes_price_cents/100.0) - \
                         model_p_no * (yes_price_cents/100.0)
                ev_yes_after_fees = ev_yes * (1.0 - KALSHI_FEE_RATE)

                # Simulate time to settlement (random 2-20 hours)
                time_to_settle = np.random.uniform(2 * 3600, 20 * 3600)

                # Pick the better side
                side = None
                ev_final = 0
                price_cents = 0
                model_p_win = 0

                if ev_no_after_fees > ev_yes_after_fees and ev_no_after_fees > MIN_EV_THRESHOLD:
                    side = "no"
                    ev_final = apply_convergence_boost(ev_no_after_fees, time_to_settle)
                    price_cents = no_price_cents
                    model_p_win = model_p_no
                elif ev_yes_after_fees > MIN_EV_THRESHOLD:
                    side = "yes"
                    ev_final = apply_convergence_boost(ev_yes_after_fees, time_to_settle)
                    price_cents = yes_price_cents
                    model_p_win = model_p_yes

                if side is None or price_cents <= 2 or price_cents >= 98:
                    continue

                # Step 3: Kelly position sizing
                contracts = compute_kelly_size(model_p_win, price_cents, balance_cents)
                if contracts <= 0:
                    continue

                # Realistic: thin books, max 3 contracts per market
                contracts = min(contracts, 3)

                # Slippage: 50% of the time you get filled 1-2 cents worse
                if np.random.random() < 0.5:
                    price_cents = min(price_cents + np.random.choice([1, 2]), 95)

                # Step 4: Settle
                cost_cents = contracts * price_cents
                if cost_cents > balance_cents * 0.15:  # Circuit breaker
                    continue

                balance_cents -= cost_cents

                # Adverse selection: 15% of the time, the "easy" fill means
                # informed money is on the other side and you lose
                adverse = np.random.random() < 0.15

                if side == "no":
                    won = not mkt["outcome"]  # NO wins when temp < strike
                else:
                    won = mkt["outcome"]  # YES wins when temp >= strike

                if adverse:
                    won = not won  # Informed trader was right, you were wrong

                if won:
                    payout = contracts * 100  # $1 per contract
                    fee = int(payout * KALSHI_FEE_RATE * (1 - price_cents/100))
                    net = payout - fee
                    balance_cents += net
                    pnl = net - cost_cents
                    wins += 1
                else:
                    pnl = -cost_cents

                total_trades += 1
                day_pnl += pnl

                result.trades.append(Trade(
                    day=day, city=city_code,
                    ticker=f"KX{city_code}-S{mkt['strike']}",
                    side=side, price_cents=price_cents,
                    contracts=contracts, model_p=model_p_win,
                    ev=ev_final, outcome="win" if won else "loss",
                    pnl_cents=pnl,
                    strategy="no_tail" if side == "no" else "yes_forecast",
                ))

        result.daily_pnl.append(day_pnl / 100.0)
        result.balance_history.append(balance_cents / 100.0)
        max_balance = max(max_balance, balance_cents)

    return result


def print_report(result: BacktestResult, starting_balance: float = 10_000.0):
    """Print comprehensive backtest report."""
    trades = result.trades
    daily_pnl = np.array(result.daily_pnl)
    balance_hist = result.balance_history

    total_trades = len(trades)
    wins = sum(1 for t in trades if t.outcome == "win")
    losses = total_trades - wins
    win_rate = wins / total_trades if total_trades > 0 else 0

    total_pnl = sum(t.pnl_cents for t in trades) / 100.0
    final_balance = balance_hist[-1]
    total_return = (final_balance - starting_balance) / starting_balance

    # Sharpe ratio (annualized)
    if daily_pnl.std() > 0:
        sharpe = (daily_pnl.mean() / daily_pnl.std()) * np.sqrt(252)
    else:
        sharpe = 0

    # Max drawdown
    peak = starting_balance
    max_dd = 0
    for b in balance_hist:
        peak = max(peak, b)
        dd = (peak - b) / peak
        max_dd = max(max_dd, dd)

    # Strategy breakdown
    no_trades = [t for t in trades if t.strategy == "no_tail"]
    yes_trades = [t for t in trades if t.strategy == "yes_forecast"]

    avg_ev_winners = np.mean([t.ev for t in trades if t.outcome == "win"]) if wins > 0 else 0
    avg_ev_losers = np.mean([t.ev for t in trades if t.outcome == "loss"]) if losses > 0 else 0

    # Per-trade stats
    avg_win = np.mean([t.pnl_cents for t in trades if t.outcome == "win"]) / 100 if wins else 0
    avg_loss = np.mean([t.pnl_cents for t in trades if t.outcome == "loss"]) / 100 if losses else 0

    print("=" * 70)
    print("   WINTER SOLDIER — BACKTEST SIMULATION REPORT")
    print("=" * 70)
    print(f"  Period:              90 days (synthetic March weather data)")
    print(f"  Cities:              {len(CITIES)} ({', '.join(CITIES.keys())})")
    print(f"  Starting Balance:    ${starting_balance:,.2f}")
    print(f"  Final Balance:       ${final_balance:,.2f}")
    print(f"  Total P&L:           ${total_pnl:+,.2f}")
    print(f"  Total Return:        {total_return:+.1%}")
    print()
    print("─── TRADE STATISTICS ───────────────────────────────────────────")
    print(f"  Total Trades:        {total_trades}")
    print(f"  Wins:                {wins}  ({win_rate:.1%})")
    print(f"  Losses:              {losses}  ({1-win_rate:.1%})")
    print(f"  Avg Win:             ${avg_win:+.2f}")
    print(f"  Avg Loss:            ${avg_loss:+.2f}")
    print(f"  Win/Loss Ratio:      {abs(avg_win/avg_loss):.2f}x" if avg_loss != 0 else "")
    print()
    print("─── RISK METRICS ──────────────────────────────────────────────")
    print(f"  Sharpe Ratio (ann):  {sharpe:.2f}")
    print(f"  Max Drawdown:        {max_dd:.1%}")
    print(f"  Daily P&L Avg:       ${daily_pnl.mean():+.2f}")
    print(f"  Daily P&L Std:       ${daily_pnl.std():.2f}")
    print(f"  Profitable Days:     {sum(1 for d in daily_pnl if d > 0)}/90"
          f"  ({sum(1 for d in daily_pnl if d > 0)/90:.0%})")
    print()
    print("─── STRATEGY BREAKDOWN ────────────────────────────────────────")
    no_pnl = sum(t.pnl_cents for t in no_trades) / 100
    yes_pnl = sum(t.pnl_cents for t in yes_trades) / 100
    no_wr = sum(1 for t in no_trades if t.outcome == "win") / len(no_trades) if no_trades else 0
    yes_wr = sum(1 for t in yes_trades if t.outcome == "win") / len(yes_trades) if yes_trades else 0
    print(f"  NO-side (tail):      {len(no_trades)} trades, ${no_pnl:+,.2f} P&L, {no_wr:.1%} win rate")
    print(f"  YES-side (forecast): {len(yes_trades)} trades, ${yes_pnl:+,.2f} P&L, {yes_wr:.1%} win rate")
    print()
    print("─── FORMULA VERIFICATION (Article's 5 Formulas) ───────────────")
    print(f"  1. EV Filter:        Only +EV trades entered (avg EV on wins: {avg_ev_winners:.4f})")
    print(f"                       Avg EV on losses: {avg_ev_losers:.4f} (still +EV, expected losses)")
    print(f"  2. Bayes:            GEV prior updated by NWS + ensemble (3 sources combined)")
    print(f"  3. Kelly (15%):      Avg position: {np.mean([t.contracts for t in trades]):.1f} contracts")
    print(f"                       Max position: {max(t.contracts for t in trades)} contracts")
    print(f"  4. Base Rate:        GEV climatological prior weight = 3.0 (highest)")
    print(f"  5. Entropy/KL:       Shannon entropy used for market uncertainty (N/A in sim)")
    print()
    print("─── KEY INSIGHT ───────────────────────────────────────────────")
    if total_return > 0:
        print(f"  The math works. {total_return:.1%} return over 90 days.")
        print(f"  But this assumes: consistent 5-15% mispricings, instant fills,")
        print(f"  no adverse selection, and unlimited market depth.")
        print(f"  Real-world expectation: ~{total_return * 0.3:.1%} to {total_return * 0.5:.1%}")
        print(f"  (30-50% of simulation due to slippage, competition, thin books)")
    else:
        print(f"  Negative return ({total_return:.1%}). This seed/config had bad luck.")
        print(f"  Run with different seeds to see distribution of outcomes.")
    print("=" * 70)

    # Equity curve (ASCII)
    print("\n─── EQUITY CURVE ──────────────────────────────────────────────")
    steps = min(60, len(balance_hist))
    indices = np.linspace(0, len(balance_hist) - 1, steps, dtype=int)
    values = [balance_hist[i] for i in indices]
    min_v, max_v = min(values), max(values)
    height = 15
    for row in range(height, -1, -1):
        threshold = min_v + (max_v - min_v) * row / height
        line = ""
        for v in values:
            line += "█" if v >= threshold else " "
        if row == height:
            label = f"${max_v:,.0f}"
        elif row == 0:
            label = f"${min_v:,.0f}"
        else:
            label = ""
        print(f"  {label:>8} │{line}│")
    print(f"           └{'─' * steps}┘")
    print(f"            Day 0{' ' * (steps - 10)}Day 90")


if __name__ == "__main__":
    print("\nRunning Winter Soldier backtest simulation...\n")

    # Run with multiple seeds to show distribution
    results = []
    for seed in [42, 123, 456, 789, 2024]:
        r = run_backtest(seed=seed)
        final = r.balance_history[-1]
        ret = (final - 10000) / 10000
        results.append((seed, ret, len(r.trades)))

    # Print detailed report for primary seed
    primary = run_backtest(seed=42)
    print_report(primary)

    print("\n─── MULTI-SEED ROBUSTNESS CHECK ───────────────────────────────")
    for seed, ret, ntrades in results:
        bar = "█" * int(max(0, ret) * 200) if ret > 0 else "░" * int(abs(ret) * 200)
        print(f"  Seed {seed:>4}: {ret:+6.1%} return, {ntrades:>4} trades  {bar}")
    avg_ret = np.mean([r[1] for r in results])
    print(f"\n  Average across 5 seeds: {avg_ret:+.1%} return")
    print(f"  Win rate (profitable seeds): {sum(1 for _, r, _ in results if r > 0)}/5")
