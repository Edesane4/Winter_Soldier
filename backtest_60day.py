#!/usr/bin/env python3
"""
Winter Soldier STRIKER Mode — 60-Day Monte Carlo Backtest
==========================================================
Simulates WS performance over 60 trading days using GEV climatological
distributions fitted on 900+ historical observations per city/metric.

Methodology:
  1. For each trading day, generate realistic temperature scenarios using
     GEV parameters from the agent's database (same distributions WS uses live).
  2. For each of 10 cities × 2 metrics (high/low), determine the actual temp
     from the GEV distribution, then identify striker-eligible markets.
  3. A market is striker-eligible when the forecast gap from strike is large
     enough that WS would classify it as LOCK or ELITE tier.
  4. Position sizing uses the updated percentages: 65% OBSERVED/PHYSICS,
     30% SETTLEMENT, 20% ELITE.
  5. NO contracts are bought at the market price (simulated from distance-to-strike),
     +1c fee adjustment per user instructions. Sold at 99c.
  6. Actual outcome determined by the simulated "real" temperature.

Key assumptions:
  - 10 cities, 2 metrics each = 20 potential markets per day
  - Each market has multiple strike levels (brackets)
  - Liquidity always available (per user: round up 1c for slippage)
  - Maker fees: $0 (limit orders)
  - Starting balance: $450
  - MAX_CONCURRENT = 8 positions
"""

import numpy as np
import random
from scipy.stats import genextreme as gev
from collections import defaultdict

# === CONFIGURATION ===
STARTING_BALANCE_CENTS = 45_000  # $450.00
MAX_CONCURRENT = 8
SELL_PRICE = 99  # cents — sell at 99c
DAYS = 60
SEEDS = 5  # Run multiple seeds for robustness

# Position caps by tier (% of portfolio value)
OBSERVED_PHYSICS_PCT = 0.65
SETTLEMENT_PCT = 0.30
ELITE_PCT = 0.20

# City configurations with GEV parameters (from DB, fitted on 885-930 observations)
# Format: (shape, loc, scale) for GEV distribution
# GEV location ≈ typical temp, scale ≈ variability, shape ≈ tail behavior
CITY_GEV = {
    "NY":  {"high": (0.1883, 49.30, 9.55), "low": (0.2464, 40.84, 7.93)},
    "CHI": {"high": (0.1726, 45.80, 11.36), "low": (4.9405, 2.19, 0.96)},
    "MIA": {"high": None, "low": (0.0183, 69.81, 4.77)},  # MIA high GEV not in DB
    "LAX": {"high": (-0.0256, 63.42, 4.66), "low": (0.2094, 53.79, 3.46)},
    "DEN": {"high": (3.7578, 78.99, 4.93), "low": (0.1495, 31.69, 7.60)},
    "AUS": {"low": (0.2687, 54.45, 10.14)},
    "PHX": {"high": (4.6258, 101.65, 1.61)},
    "SEA": {"high": (0.1223, 51.28, 5.57)},
}

# Approximate March/April climatological means for cities without GEV
# (used for cities/metrics where GEV isn't in the DB)
CLIMATE_DEFAULTS = {
    "MIA": {"high": (82, 4.0)},   # mean, std
    "AUS": {"high": (76, 8.0)},
    "ATL": {"high": (68, 7.0), "low": (48, 6.0)},
    "DAL": {"high": (72, 8.0), "low": (50, 7.0)},
    "PHX": {"low": (55, 5.0)},
    "SEA": {"low": (40, 4.0)},
}

# City physics rates for lock detection (same as agent)
CITY_PHYSICS = {
    "NY":  {"heating": 5.5, "cooling": 4.5, "buffer": 6.0},
    "CHI": {"heating": 6.5, "cooling": 6.0, "buffer": 5.0},
    "MIA": {"heating": 4.0, "cooling": 3.5, "buffer": 5.0},
    "LAX": {"heating": 8.0, "cooling": 4.0, "buffer": 8.0},
    "DEN": {"heating": 10.0, "cooling": 8.0, "buffer": 10.0},
    "AUS": {"heating": 6.0, "cooling": 7.0, "buffer": 5.0},
    "ATL": {"heating": 5.5, "cooling": 5.0, "buffer": 6.0},
    "PHX": {"heating": 8.0, "cooling": 6.0, "buffer": 5.0},
    "DAL": {"heating": 6.0, "cooling": 7.0, "buffer": 5.0},
    "SEA": {"heating": 3.5, "cooling": 3.0, "buffer": 5.0},
}


def sample_temp(city, metric, rng):
    """Sample a realistic daily temperature from GEV or normal distribution."""
    gev_params = CITY_GEV.get(city, {}).get(metric)
    if gev_params:
        shape, loc, scale = gev_params
        # scipy GEV uses c = -shape (sign convention)
        return float(gev.rvs(-shape, loc=loc, scale=scale, random_state=rng))
    defaults = CLIMATE_DEFAULTS.get(city, {}).get(metric)
    if defaults:
        mean, std = defaults
        return float(rng.normal(mean, std))
    return None


def generate_strikes(actual_temp, metric, city):
    """Generate realistic Kalshi strike levels around the actual temperature."""
    strikes = []
    # Kalshi offers strikes at integer and half-degree intervals
    # Typical range: actual ± 20°F in 1-2°F increments
    base = round(actual_temp)

    if metric == "high":
        # HIGH markets: "Will high be above X?" — NO wins if high stays below X
        # Profitable NO trades are strikes ABOVE the actual high
        for offset in range(3, 25, 1):
            strike = base + offset
            # NO price depends on how far strike is from actual
            gap = strike - actual_temp
            if gap <= 0:
                continue
            # Approximate NO price: further from actual = higher NO price (more certain)
            if gap >= 20:
                no_price = random.choice([95, 96, 97])
            elif gap >= 15:
                no_price = random.choice([93, 94, 95, 96])
            elif gap >= 10:
                no_price = random.choice([88, 90, 92, 94])
            elif gap >= 7:
                no_price = random.choice([82, 85, 88, 90])
            elif gap >= 5:
                no_price = random.choice([72, 75, 78, 82])
            else:
                no_price = random.choice([55, 60, 65, 70])

            strikes.append({
                "strike": strike,
                "direction": "above",
                "gap": gap,
                "no_price": no_price,
            })
    else:
        # LOW markets: "Will low be below X?" — NO wins if low stays above X
        for offset in range(3, 25, 1):
            strike = base - offset
            gap = actual_temp - strike
            if gap <= 0:
                continue
            if gap >= 20:
                no_price = random.choice([95, 96, 97])
            elif gap >= 15:
                no_price = random.choice([93, 94, 95, 96])
            elif gap >= 10:
                no_price = random.choice([88, 90, 92, 94])
            elif gap >= 7:
                no_price = random.choice([82, 85, 88, 90])
            elif gap >= 5:
                no_price = random.choice([72, 75, 78, 82])
            else:
                no_price = random.choice([55, 60, 65, 70])

            strikes.append({
                "strike": strike,
                "direction": "below",
                "gap": gap,
                "no_price": no_price,
            })

    return strikes


def classify_opportunity(gap, no_price, city):
    """
    Classify a market opportunity into lock tier based on temperature gap.
    Returns (tier, position_pct) or (None, 0).
    """
    physics = CITY_PHYSICS[city]
    buffer = physics["buffer"]

    # OBSERVED/PHYSICS: gap exceeds maximum possible movement + buffer
    # (simulates afternoon when peak is past and temp can't reach strike)
    max_move = max(physics["heating"], physics["cooling"]) * 6 + buffer  # 6hrs left
    if gap > max_move:
        return ("OBSERVED", OBSERVED_PHYSICS_PCT)

    # SETTLEMENT: 3+ sources show 15°F+ gap (simulated as gap > 15 with high NO price)
    if gap >= 15 and no_price >= 85:
        return ("SETTLEMENT", SETTLEMENT_PCT)

    # ELITE: gap 8-15°F with high confidence (99%+ P(NO))
    # NO price >= 80 indicates market strongly agrees
    if gap >= 8 and no_price >= 80:
        # Compute approximate P(NO) from gap using normal CDF
        from scipy.stats import norm
        # Forecast error std dev varies by source: ~2-4°F
        p_yes = float(norm.sf(gap, loc=0, scale=3.5))  # P(temp moves gap degrees)
        p_no = 1.0 - p_yes
        if p_no >= 0.99:
            return ("ELITE", ELITE_PCT)

    return (None, 0)


def determine_actual_outcome(actual_temp, strike, direction):
    """Determine if NO wins based on actual temperature."""
    if direction == "above":
        return actual_temp < strike  # NO wins if high didn't reach strike
    else:
        return actual_temp > strike  # NO wins if low didn't drop to strike


def run_single_backtest(seed):
    """Run one 60-day backtest with given seed."""
    rng = np.random.RandomState(seed)
    random.seed(seed)

    cash_cents = STARTING_BALANCE_CENTS
    open_positions = []
    closed_trades = []
    daily_log = []

    cities = list(CITY_PHYSICS.keys())
    metrics = ["high", "low"]

    for day in range(DAYS):
        day_label = f"Day {day + 1:>2}"
        day_trades = 0
        day_profit = 0

        # Resolve previous day positions
        newly_closed = []
        for pos in open_positions[:]:
            if pos["resolve_day"] <= day:
                if pos["won"]:
                    payout = pos["contracts"] * SELL_PRICE
                else:
                    payout = 0
                profit = payout - pos["cost"]
                cash_cents += payout
                closed_trades.append({**pos, "payout": payout, "profit": profit})
                newly_closed.append(pos)
                open_positions.remove(pos)

        # Portfolio value for position sizing
        portfolio_cents = cash_cents + sum(
            p["contracts"] * SELL_PRICE for p in open_positions
        )

        # Generate today's actual temperatures for all cities
        actual_temps = {}
        for city in cities:
            for metric in metrics:
                temp = sample_temp(city, metric, rng)
                if temp is not None:
                    actual_temps[(city, metric)] = temp

        # Scan all markets for opportunities
        opportunities = []
        for (city, metric), actual_temp in actual_temps.items():
            strikes = generate_strikes(actual_temp, metric, city)
            for s in strikes:
                tier, pct = classify_opportunity(s["gap"], s["no_price"], city)
                if tier is None:
                    continue
                if s["no_price"] < 50 or s["no_price"] > 98:
                    continue  # Price filter

                won = determine_actual_outcome(actual_temp, s["strike"], s["direction"])
                buy_price = s["no_price"] + 1  # +1c for slippage per user instructions
                if buy_price > 98:
                    buy_price = 98
                profit_per = SELL_PRICE - buy_price if won else -buy_price
                roi = profit_per / buy_price * 100

                opportunities.append({
                    "city": city,
                    "metric": metric,
                    "strike": s["strike"],
                    "direction": s["direction"],
                    "gap": s["gap"],
                    "no_price": s["no_price"],
                    "buy_price": buy_price,
                    "tier": tier,
                    "position_pct": pct,
                    "won": won,
                    "roi": roi,
                    "actual_temp": actual_temp,
                })

        # Rank by capital efficiency (ROI × gap magnitude)
        opportunities.sort(key=lambda x: (
            -x["gap"],  # Larger gaps first (more certain)
            -x["roi"],
        ))

        # Execute top opportunities respecting concurrent limits
        slots = MAX_CONCURRENT - len(open_positions)
        executed_tickers = set()

        for opp in opportunities:
            if slots <= 0:
                break

            # One trade per city/metric combo per day
            key = (opp["city"], opp["metric"])
            if key in executed_tickers:
                continue

            # Position sizing
            portfolio_cents = cash_cents + sum(
                p["contracts"] * SELL_PRICE for p in open_positions
            )
            deployable = min(
                int(portfolio_cents * opp["position_pct"]),
                cash_cents
            )

            if deployable < opp["buy_price"]:
                continue

            contracts = deployable // opp["buy_price"]
            if contracts == 0:
                continue

            cost = contracts * opp["buy_price"]
            cash_cents -= cost

            open_positions.append({
                "day": day,
                "resolve_day": day + 1,
                "city": opp["city"],
                "metric": opp["metric"],
                "strike": opp["strike"],
                "direction": opp["direction"],
                "gap": opp["gap"],
                "tier": opp["tier"],
                "contracts": contracts,
                "buy_price": opp["buy_price"],
                "cost": cost,
                "won": opp["won"],
                "actual_temp": opp["actual_temp"],
            })

            executed_tickers.add(key)
            slots -= 1
            day_trades += 1

            if opp["won"]:
                day_profit += contracts * (SELL_PRICE - opp["buy_price"])
            else:
                day_profit -= cost

        portfolio_end = cash_cents + sum(
            p["contracts"] * SELL_PRICE for p in open_positions
        )
        daily_log.append({
            "day": day + 1,
            "trades": day_trades,
            "profit": day_profit,
            "portfolio": portfolio_end,
        })

    # Close remaining positions
    for pos in open_positions:
        if pos["won"]:
            payout = pos["contracts"] * SELL_PRICE
        else:
            payout = 0
        profit = payout - pos["cost"]
        cash_cents += payout
        closed_trades.append({**pos, "payout": payout, "profit": profit})

    final_balance = cash_cents
    total_profit = final_balance - STARTING_BALANCE_CENTS
    total_roi = (total_profit / STARTING_BALANCE_CENTS) * 100

    total_trades = len(closed_trades)
    wins = sum(1 for t in closed_trades if t["profit"] > 0)
    losses = sum(1 for t in closed_trades if t["profit"] <= 0)
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

    total_invested = sum(t["cost"] for t in closed_trades)
    total_payout = sum(t.get("payout", 0) for t in closed_trades)
    avg_roi = ((total_payout - total_invested) / total_invested * 100) if total_invested > 0 else 0

    # Tier breakdown
    tier_stats = defaultdict(lambda: {"trades": 0, "wins": 0, "profit": 0, "invested": 0})
    for t in closed_trades:
        tier = t["tier"]
        tier_stats[tier]["trades"] += 1
        tier_stats[tier]["invested"] += t["cost"]
        if t["profit"] > 0:
            tier_stats[tier]["wins"] += 1
            tier_stats[tier]["profit"] += t["profit"]
        else:
            tier_stats[tier]["profit"] += t["profit"]

    # Max drawdown
    peak = STARTING_BALANCE_CENTS
    max_dd = 0
    for dl in daily_log:
        if dl["portfolio"] > peak:
            peak = dl["portfolio"]
        dd = (peak - dl["portfolio"]) / peak * 100
        if dd > max_dd:
            max_dd = dd

    return {
        "seed": seed,
        "final_balance": final_balance,
        "total_profit": total_profit,
        "total_roi": total_roi,
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "avg_roi": avg_roi,
        "tier_stats": dict(tier_stats),
        "max_drawdown": max_dd,
        "daily_log": daily_log,
        "closed_trades": closed_trades,
        "total_invested": total_invested,
    }


def main():
    print("=" * 78)
    print("  WINTER SOLDIER STRIKER — 60-DAY MONTE CARLO BACKTEST")
    print(f"  Starting Balance: ${STARTING_BALANCE_CENTS / 100:,.2f}")
    print(f"  Period: 60 trading days | {SEEDS} simulation seeds")
    print(f"  Position Caps: OBSERVED/PHYSICS {OBSERVED_PHYSICS_PCT:.0%} | "
          f"SETTLEMENT {SETTLEMENT_PCT:.0%} | ELITE {ELITE_PCT:.0%}")
    print(f"  Pricing: Buy at NO_price + 1c (slippage) | Sell at 99c")
    print("=" * 78)

    all_results = []

    for seed in range(42, 42 + SEEDS):
        result = run_single_backtest(seed)
        all_results.append(result)

    # === DETAILED RESULTS FOR BEST SEED ===
    best = max(all_results, key=lambda x: x["total_roi"])
    worst = min(all_results, key=lambda x: x["total_roi"])
    median = sorted(all_results, key=lambda x: x["total_roi"])[SEEDS // 2]

    for label, r in [("MEDIAN SCENARIO", median), ("BEST CASE", best), ("WORST CASE", worst)]:
        print(f"\n{'─' * 78}")
        print(f"  {label} (seed={r['seed']})")
        print(f"{'─' * 78}")
        print(f"  Final Balance:     ${r['final_balance'] / 100:>12,.2f}")
        print(f"  Total P&L:         ${r['total_profit'] / 100:>+12,.2f}")
        print(f"  ROI:               {r['total_roi']:>+12.2f}%")
        print(f"  Total Trades:      {r['total_trades']:>12}")
        print(f"  Win / Loss:        {r['wins']}W / {r['losses']}L")
        print(f"  Win Rate:          {r['win_rate']:>12.1f}%")
        print(f"  Avg ROI/Trade:     {r['avg_roi']:>+12.2f}%")
        print(f"  Max Drawdown:      {r['max_drawdown']:>12.2f}%")
        print(f"  Capital Deployed:  ${r['total_invested'] / 100:>12,.2f}")

        print(f"\n  TIER BREAKDOWN:")
        print(f"  {'Tier':<12} {'Trades':>7} {'Wins':>6} {'Win%':>7} {'Profit':>12} {'Invested':>12} {'ROI':>8}")
        for tier in ["OBSERVED", "SETTLEMENT", "ELITE"]:
            ts = r["tier_stats"].get(tier, {"trades": 0, "wins": 0, "profit": 0, "invested": 0})
            if ts["trades"] > 0:
                wr = ts["wins"] / ts["trades"] * 100
                tr = ts["profit"] / ts["invested"] * 100 if ts["invested"] > 0 else 0
                print(f"  {tier:<12} {ts['trades']:>7} {ts['wins']:>6} {wr:>6.1f}% "
                      f"${ts['profit'] / 100:>+11,.2f} ${ts['invested'] / 100:>11,.2f} {tr:>+7.1f}%")

    # === PORTFOLIO GROWTH CHART (median scenario) ===
    print(f"\n{'─' * 78}")
    print(f"  PORTFOLIO GROWTH — MEDIAN SCENARIO (60 days)")
    print(f"{'─' * 78}")
    dl = median["daily_log"]

    # Show every 5 days + first and last
    show_days = [0] + list(range(4, DAYS, 5)) + [DAYS - 1]
    show_days = sorted(set(show_days))

    max_val = max(d["portfolio"] for d in dl)
    bar_width = 40

    for i in show_days:
        d = dl[i]
        bar_len = int(d["portfolio"] / max_val * bar_width)
        bar = "█" * bar_len
        print(f"  Day {d['day']:>2} │ ${d['portfolio'] / 100:>10,.2f} │{bar}")

    # === AGGREGATE STATISTICS ===
    print(f"\n{'=' * 78}")
    print(f"  AGGREGATE STATISTICS ACROSS {SEEDS} SIMULATIONS")
    print(f"{'=' * 78}")

    rois = [r["total_roi"] for r in all_results]
    finals = [r["final_balance"] / 100 for r in all_results]
    win_rates = [r["win_rate"] for r in all_results]
    drawdowns = [r["max_drawdown"] for r in all_results]

    print(f"  {'Metric':<25} {'Mean':>10} {'Median':>10} {'Min':>10} {'Max':>10}")
    print(f"  {'─' * 25} {'─' * 10} {'─' * 10} {'─' * 10} {'─' * 10}")
    print(f"  {'Final Balance ($)':<25} {np.mean(finals):>10,.2f} {np.median(finals):>10,.2f} "
          f"{min(finals):>10,.2f} {max(finals):>10,.2f}")
    print(f"  {'Total ROI (%)':<25} {np.mean(rois):>+10.2f} {np.median(rois):>+10.2f} "
          f"{min(rois):>+10.2f} {max(rois):>+10.2f}")
    print(f"  {'Win Rate (%)':<25} {np.mean(win_rates):>10.1f} {np.median(win_rates):>10.1f} "
          f"{min(win_rates):>10.1f} {max(win_rates):>10.1f}")
    print(f"  {'Max Drawdown (%)':<25} {np.mean(drawdowns):>10.2f} {np.median(drawdowns):>10.2f} "
          f"{min(drawdowns):>10.2f} {max(drawdowns):>10.2f}")

    total_trades_all = [r["total_trades"] for r in all_results]
    print(f"  {'Trades (60 days)':<25} {np.mean(total_trades_all):>10.0f} {np.median(total_trades_all):>10.0f} "
          f"{min(total_trades_all):>10} {max(total_trades_all):>10}")

    # === PROJECTED RETURNS ===
    print(f"\n{'─' * 78}")
    print(f"  PROJECTED RETURNS (based on median daily compounding)")
    print(f"{'─' * 78}")

    # Calculate daily compound rate from median scenario
    median_daily_rate = (median["final_balance"] / STARTING_BALANCE_CENTS) ** (1.0 / DAYS) - 1

    for period_name, period_days in [("60 days", 60), ("90 days", 90),
                                       ("6 months", 180), ("1 year", 365)]:
        projected = STARTING_BALANCE_CENTS * (1 + median_daily_rate) ** period_days
        projected_roi = (projected / STARTING_BALANCE_CENTS - 1) * 100
        print(f"  {period_name:<12} ${projected / 100:>12,.2f}  ({projected_roi:>+.1f}%)")

    # === LOSS ANALYSIS ===
    print(f"\n{'─' * 78}")
    print(f"  LOSS ANALYSIS — MEDIAN SCENARIO")
    print(f"{'─' * 78}")

    loss_trades = [t for t in median["closed_trades"] if t["profit"] <= 0]
    if loss_trades:
        print(f"  Total losses: {len(loss_trades)}")
        for lt in loss_trades[:10]:
            print(f"    {lt['city']:<4} {lt['metric']:<4} strike={lt['strike']}°F "
                  f"gap={lt['gap']:.0f}°F actual={lt['actual_temp']:.1f}°F "
                  f"tier={lt['tier']} loss=${lt['profit'] / 100:.2f}")
        if len(loss_trades) > 10:
            print(f"    ... and {len(loss_trades) - 10} more")
        total_loss = sum(t["profit"] for t in loss_trades)
        print(f"  Total loss amount: ${total_loss / 100:,.2f}")
    else:
        print("  ZERO losses in median scenario!")

    print(f"\n{'=' * 78}")
    print(f"  BACKTEST COMPLETE")
    print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
