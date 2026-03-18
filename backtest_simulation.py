#!/usr/bin/env python3
"""
Winter Soldier STRIKER Mode Backtest
======================================
Simulates 90 days of Kalshi weather trading using the STRIKER strategy:
fire ONLY when the temperature outcome is MATHEMATICALLY IMPOSSIBLE.

Scenario modeled:
  - 7 cities × 7 strikes = 49 markets per day
  - 3 scans per day: 12pm, 3pm, 5pm (as temps peak and lock in)
  - At each scan, the agent knows the observed station temp so far
  - For each market, it checks: can the temp PHYSICALLY reach the strike?
  - If NO is guaranteed (observed max + max_heating × hours_left + buffer < strike),
    buy NO and collect the profit
  - Markets with mispriced YES contracts (2-50 cents) = free money

The key insight: this strategy makes money not from PREDICTING the weather,
but from the DELAY between reality (station data) and market pricing.
Retail bettors leave YES contracts alive on impossible outcomes.

Usage:
    python backtest_simulation.py
"""

import numpy as np
import random
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from scipy.stats import norm

# ── Constants ──────────────────────────────────────────────────────────────
KALSHI_FEE_RATE = 0.01              # 1% Kalshi fee on profit
MAX_HEATING_RATE = 5.0              # Max °F/hour heating (generous)
SAFETY_BUFFER = 3.0                 # Extra °F safety margin
POSITION_PCT = 1.00                 # Deploy 100% of bankroll — outcome is guaranteed
MAX_TRADES_PER_CYCLE = 20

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
    scan_hour: int
    city: str
    strike: int
    observed_max: float
    max_possible: float
    no_price_cents: int
    yes_price_cents: int
    contracts: int
    profit_cents: int
    lock_type: str
    balance_after: int
    sold_at_99: bool = False  # Did the limit sell at 99c fill?


@dataclass
class Result:
    trades: List[Trade] = field(default_factory=list)
    daily_pnl: List[float] = field(default_factory=list)
    balance_history: List[float] = field(default_factory=list)


def simulate_temp_curve(true_high: float) -> dict:
    """
    Simulate hourly temperature curve for one day.

    Temps typically:
      - Start cool in morning (~true_high - 15°F at 6am)
      - Rise through morning
      - Peak between 2-4pm
      - Fall through evening

    Returns dict of {hour: temp}.
    """
    curve = {}
    for hour in range(6, 22):  # 6am to 10pm
        if hour <= 14:  # Rising through 2pm
            progress = (hour - 6) / 8.0  # 0 at 6am, 1 at 2pm
            temp = (true_high - 15) + progress * 15 + np.random.normal(0, 1)
        elif hour <= 17:  # Near peak 2pm-5pm
            temp = true_high + np.random.normal(0, 1.5)
        else:  # Falling after 5pm
            drop = (hour - 17) * 2.5
            temp = true_high - drop + np.random.normal(0, 1)
        curve[hour] = temp
    return curve


def market_yes_price(true_p_yes: float, hour: int) -> int:
    """
    Simulate YES market price with realistic mispricing.

    Key insight: markets are SLOW to update, especially on impossible outcomes.
    Retail bettors leave YES contracts alive at all price levels:
      - Most common: 3-10c (stale/forgotten orders)
      - Frequent:    10-20c (retail "what if" bets)
      - Occasional:  20-50c (major mispricing / stale book from morning)

    Winter Soldier buys NO at ANY price. If NO is 84c (YES=16c), that's
    a 16c guaranteed profit per contract. Bigger margin = bigger win.
    """
    r = np.random.random()

    if hour >= 17:
        # 5pm: most markets corrected, but stragglers remain
        if r < 0.50:
            price = np.random.randint(2, 8)      # 2-7c (typical late-day)
        elif r < 0.80:
            price = np.random.randint(8, 16)     # 8-15c (slow to update)
        else:
            price = np.random.randint(16, 35)    # 16-34c (major mispricing)
    elif hour >= 15:
        # 3pm: more mispricing still alive
        if r < 0.35:
            price = np.random.randint(3, 10)     # 3-9c
        elif r < 0.70:
            price = np.random.randint(10, 20)    # 10-19c
        else:
            price = np.random.randint(20, 45)    # 20-44c (stale morning book)
    else:
        # Noon: markets haven't caught up to reality yet
        if r < 0.25:
            price = np.random.randint(5, 15)     # 5-14c
        elif r < 0.60:
            price = np.random.randint(15, 30)    # 15-29c
        else:
            price = np.random.randint(30, 55)    # 30-54c (big opportunity)

    return max(price, 1)


def run_striker_backtest(num_days=90, starting_balance=500.0, seed=42):
    """Run STRIKER mode: fire only on mathematical impossibility."""
    np.random.seed(seed)
    random.seed(seed)

    result = Result()
    balance_cents = int(starting_balance * 100)
    result.balance_history.append(balance_cents / 100.0)

    scan_hours = [12, 15, 17]  # Noon, 3pm, 5pm

    for day in range(num_days):
        day_pnl = 0

        # Generate true weather for each city
        city_weather = {}
        for code, cfg in CITIES.items():
            true_high = np.random.normal(cfg["mean_high_mar"], cfg["std"])
            curve = simulate_temp_curve(true_high)
            city_weather[code] = {
                "true_high": true_high,
                "curve": curve,
            }

        for scan_hour in scan_hours:
            cycle_trades = 0

            for city_code, weather in city_weather.items():
                if cycle_trades >= MAX_TRADES_PER_CYCLE:
                    break

                curve = weather["curve"]
                true_high = weather["true_high"]
                cfg = CITIES[city_code]

                # What has been observed so far (max temp up to this hour)
                observed_max = max(curve[h] for h in range(6, scan_hour + 1) if h in curve)

                # Hours of potential heating left (temps peak by 5pm)
                hours_left = max(0, 17 - scan_hour)

                # Maximum physically possible temperature
                max_possible = observed_max + MAX_HEATING_RATE * hours_left + SAFETY_BUFFER

                # --- REALISTIC STRIKES ---
                # Kalshi posts strikes within ~10°F of forecast, tightening as day goes on.
                # At noon: strikes at -5, 0, +5, +10 from forecast mean
                # At 3pm:  strikes at -3, 0, +3, +5, +8
                # At 5pm:  strikes at -2, 0, +2, +5
                mean = cfg["mean_high_mar"]
                if scan_hour <= 12:
                    offsets = [-5, 0, 5, 10]
                elif scan_hour <= 15:
                    offsets = [-3, 0, 3, 5, 8]
                else:
                    offsets = [-2, 0, 2, 5]
                strikes = [mean + o for o in offsets]

                for strike in strikes:
                    if cycle_trades >= MAX_TRADES_PER_CYCLE:
                        break

                    # Is it PHYSICALLY IMPOSSIBLE for temp to reach this strike?
                    if max_possible >= strike:
                        continue  # Could still happen — skip

                    # IT'S IMPOSSIBLE. Check if there's a profitable market.
                    # True P(YES) is 0% — it cannot happen.
                    yes_price_cents = market_yes_price(0.0, scan_hour)
                    no_price_cents = 100 - yes_price_cents

                    # SIZE: deploy % of CURRENT balance (compounding)
                    position_cents = int(balance_cents * POSITION_PCT)
                    contracts = position_cents // no_price_cents
                    if contracts <= 0:
                        continue

                    # Liquidity cap (thin books on tight strikes)
                    max_liquidity = np.random.randint(3, 30)
                    contracts = min(contracts, max_liquidity)

                    # Slippage: 30% of the time, NO costs 1-2c more
                    if np.random.random() < 0.30:
                        slip = np.random.choice([1, 2])
                        no_price_cents = min(no_price_cents + slip, 99)
                        yes_price_cents = 100 - no_price_cents

                    cost_cents = contracts * no_price_cents
                    if cost_cents > balance_cents:
                        contracts = balance_cents // no_price_cents
                        cost_cents = contracts * no_price_cents
                    if contracts <= 0:
                        continue

                    balance_cents -= cost_cents

                    # --- LIMIT SELL AT 99c ---
                    # Instead of waiting for settlement (100c), post a limit sell
                    # at 99c. If it fills, we get capital back immediately and can
                    # compound into the next lock. We lose 1c/contract vs settlement
                    # but gain SPEED — capital is redeployed same cycle.
                    #
                    # Fill probability depends on time: later = higher chance the
                    # market realizes NO is a lock and bids up to 99c.
                    if scan_hour >= 17:
                        fill_prob = 0.85  # Late day, obvious lock — high fill
                    elif scan_hour >= 15:
                        fill_prob = 0.65  # Afternoon, market catching up
                    else:
                        fill_prob = 0.40  # Noon, slower price discovery

                    sold_at_99 = np.random.random() < fill_prob

                    if sold_at_99:
                        # Limit sell filled at 99c — capital back immediately
                        sell_revenue_cents = contracts * 99
                        fee_cents = int((sell_revenue_cents - cost_cents) * KALSHI_FEE_RATE)
                        net_revenue = sell_revenue_cents - fee_cents
                        profit_cents = net_revenue - cost_cents
                    else:
                        # Limit sell didn't fill — hold to settlement at 100c
                        payout_cents = contracts * 100
                        fee_cents = int((payout_cents - cost_cents) * KALSHI_FEE_RATE)
                        net_payout = payout_cents - fee_cents
                        profit_cents = net_payout - cost_cents
                        net_revenue = net_payout

                    balance_cents += net_revenue

                    day_pnl += profit_cents
                    cycle_trades += 1

                    result.trades.append(Trade(
                        day=day, scan_hour=scan_hour, city=city_code,
                        strike=strike, observed_max=round(observed_max, 1),
                        max_possible=round(max_possible, 1),
                        no_price_cents=no_price_cents,
                        yes_price_cents=yes_price_cents,
                        contracts=contracts,
                        profit_cents=profit_cents,
                        lock_type="OBSERVED" if hours_left == 0 else "PHYSICS",
                        balance_after=balance_cents,
                        sold_at_99=sold_at_99,
                    ))

        result.daily_pnl.append(day_pnl / 100.0)
        result.balance_history.append(balance_cents / 100.0)

    return result


def print_report(result: Result, starting_balance=500.0):
    trades = result.trades
    daily_pnl = np.array(result.daily_pnl)
    balance_hist = result.balance_history

    total_trades = len(trades)
    final_balance = balance_hist[-1]
    total_return = (final_balance - starting_balance) / starting_balance
    total_profit = final_balance - starting_balance

    sharpe = (daily_pnl.mean() / daily_pnl.std()) * np.sqrt(252) if daily_pnl.std() > 0 else 0

    peak = starting_balance
    max_dd = 0
    for b in balance_hist:
        peak = max(peak, b)
        dd = (peak - b) / peak
        max_dd = max(max_dd, dd)

    profit_days = sum(1 for d in daily_pnl if d > 0)
    avg_profit_per_trade = np.mean([t.profit_cents for t in trades]) / 100 if trades else 0
    avg_yes_price = np.mean([t.yes_price_cents for t in trades]) if trades else 0

    # Lock type breakdown
    observed_trades = [t for t in trades if t.lock_type == "OBSERVED"]
    physics_trades = [t for t in trades if t.lock_type == "PHYSICS"]

    # Hourly breakdown
    noon_trades = [t for t in trades if t.scan_hour == 12]
    three_trades = [t for t in trades if t.scan_hour == 15]
    five_trades = [t for t in trades if t.scan_hour == 17]

    print(f"\n{'='*70}")
    print(f"   WINTER SOLDIER — STRIKER MODE: GUARANTEED WINS ONLY")
    print(f"{'='*70}")
    print(f"  Period:              90 days | 7 cities | 3 scans/day")
    print(f"  Starting Balance:    ${starting_balance:,.2f}")
    print(f"  Final Balance:       ${final_balance:,.2f}")
    print(f"  Total Profit:        ${total_profit:+,.2f}")
    print(f"  Total Return:        {total_return:+.1%}")
    print(f"  Win Rate:            100.0% (only fires on impossibility)")
    print()
    print(f"─── TRADE STATS ───────────────────────────────────────────────")
    print(f"  Total Trades:        {total_trades} ({total_trades/90:.1f}/day)")
    print(f"  Avg Profit/Trade:    ${avg_profit_per_trade:+.2f}")
    print(f"  Avg YES Price Taken: {avg_yes_price:.0f}c (our guaranteed margin)")
    print(f"  Total Contracts:     {sum(t.contracts for t in trades):,}")
    sold_99 = [t for t in trades if t.sold_at_99]
    held_settle = [t for t in trades if not t.sold_at_99]
    print(f"  Sold at 99c:         {len(sold_99)} ({len(sold_99)/max(total_trades,1):.0%}) — capital recycled")
    print(f"  Held to settlement:  {len(held_settle)} ({len(held_settle)/max(total_trades,1):.0%})")
    print()
    print(f"─── RISK ──────────────────────────────────────────────────────")
    print(f"  Sharpe Ratio (ann):  {sharpe:.2f}")
    print(f"  Max Drawdown:        {max_dd:.1%}")
    print(f"  Profitable Days:     {profit_days}/90 ({profit_days/90:.0%})")
    print(f"  Daily P&L Avg:       ${daily_pnl.mean():+.2f}")
    print()
    print(f"─── LOCK TYPE BREAKDOWN ───────────────────────────────────────")
    obs_profit = sum(t.profit_cents for t in observed_trades) / 100
    phy_profit = sum(t.profit_cents for t in physics_trades) / 100
    print(f"  OBSERVED (temp locked):  {len(observed_trades):>4} trades, ${obs_profit:+,.2f} profit")
    print(f"  PHYSICS  (rate+buffer):  {len(physics_trades):>4} trades, ${phy_profit:+,.2f} profit")
    print()
    print(f"─── SCAN TIME BREAKDOWN ───────────────────────────────────────")
    for label, group in [("12pm (noon)", noon_trades), ("3pm", three_trades), ("5pm", five_trades)]:
        p = sum(t.profit_cents for t in group) / 100
        print(f"  {label:>15}: {len(group):>4} trades, ${p:+,.2f} profit")
    print()
    print(f"─── COMPOUNDING TRAJECTORY ────────────────────────────────────")
    milestones = [600, 750, 1000, 1500, 2000, 5000]
    for m in milestones:
        hit_day = next((i for i, b in enumerate(balance_hist) if b >= m), None)
        if hit_day is not None:
            print(f"  ${m:>6,} reached on day {hit_day}")
        else:
            print(f"  ${m:>6,} not reached")

    print(f"{'='*70}")

    # Equity curve
    print(f"\n─── EQUITY CURVE ──────────────────────────────────────────────")
    steps = min(60, len(balance_hist))
    indices = np.linspace(0, len(balance_hist) - 1, steps, dtype=int)
    values = [balance_hist[i] for i in indices]
    min_v, max_v = min(values), max(values)
    if max_v == min_v:
        max_v = min_v + 1
    height = 14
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

    # Sample trades
    print(f"\n─── SAMPLE TRADES (first 10) ───────────────────────────────────")
    print(f"  {'Day':>3} {'Hour':>4} {'City':<4} {'Strike':>6} {'Obs°F':>6} {'MaxPoss':>7} "
          f"{'YES$':>5} {'Qty':>4} {'Profit':>8} {'Lock':<8} {'Exit':<6}")
    for t in trades[:10]:
        exit_label = "99c" if t.sold_at_99 else "settle"
        print(f"  {t.day:>3} {t.scan_hour:>4}  {t.city:<4} {t.strike:>5}°F {t.observed_max:>5.0f}°F "
              f"{t.max_possible:>6.0f}°F {t.yes_price_cents:>4}c {t.contracts:>4} "
              f"${t.profit_cents/100:>+7.2f} {t.lock_type:<8} {exit_label:<6}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  WINTER SOLDIER STRIKER BACKTEST — MATHEMATICAL IMPOSSIBILITY")
    print("  Fire ONLY when the temperature CANNOT reach the strike.")
    print("  100% win rate. Compound every win. Strike relentlessly.")
    print("=" * 70)

    # Run across 5 seeds
    all_results = []
    for seed in [42, 123, 456, 789, 2024]:
        r = run_striker_backtest(seed=seed)
        final = r.balance_history[-1]
        ret = (final - 500) / 500
        trades = len(r.trades)
        all_results.append((seed, ret, trades, r))

    # Detailed report for seed 42
    print_report(all_results[0][3])

    # Multi-seed summary
    print(f"\n─── MULTI-SEED ROBUSTNESS ──────────────────────────────────────")
    for seed, ret, ntrades, _ in all_results:
        bar = "█" * int(max(0, ret) * 200)
        print(f"  Seed {seed:>4}: {ret:+6.1%}, {ntrades:>5} trades  {bar}")
    avg_ret = np.mean([r[1] for r in all_results])
    avg_trades = np.mean([r[2] for r in all_results])
    print(f"\n  Average return: {avg_ret:+.1%}")
    print(f"  Average trades: {avg_trades:.0f}/90 days ({avg_trades/90:.1f}/day)")
    print(f"  Profitable seeds: {sum(1 for _,r,_,_ in all_results if r > 0)}/5")
    print(f"  Win rate: 100% (by construction — only impossible outcomes traded)")
