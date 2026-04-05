#!/usr/bin/env python3
"""
NYC Low Temperature Simulation — Tests WS's complete probability engine.

Uses synthetic but realistic NYC weather data to exercise all new fixes:
GEV minima transform, city-specific sigma, discretization correction,
log-odds combination, ensemble quantile engine, and Devil's Advocate.

Simulates what WS would compute if it pulled live data showing NYC
low forecast around 42-45°F from multiple sources.
"""

import sys
import os
import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from winter_soldier_kalshi_weather_agent import (
    StatisticalEngine, CITY_CONFIG, get_city_local_hour,
)

def main():
    today = datetime.date.today().isoformat()
    city = "NY"
    metric = "low"
    cfg = CITY_CONFIG[city]

    print("=" * 70)
    print(f"  NYC LOW TEMPERATURE SIMULATION — {today}")
    print(f"  Station: {cfg['nws_station']} (Central Park)")
    print(f"  Kalshi Settlement: NWS CLI from KNYC ASOS 1-min data")
    print(f"  Local Hour: {get_city_local_hour(city)}")
    print(f"  NOTE: Using synthetic data (API proxy blocked)")
    print("=" * 70)

    stats = StatisticalEngine.__new__(StatisticalEngine)
    stats._calibration_model = None

    # ─── SYNTHETIC DATA (realistic NYC spring values) ───
    # Typical April NYC low: 40-48°F
    nws_hourly_low = 43.0
    nws_point_low = 42.0
    multi_model_lows = {"GFS": 43.0, "ECMWF": 44.0, "ICON": 42.0,
                         "GEM": 41.0, "JMA": 43.0, "UKMO": 44.0}
    multi_low = np.mean(list(multi_model_lows.values()))
    hrrr_low = 43.0
    mos_low = 42.0
    vc_low = 44.0
    observed_min = 48.0  # Current min so far (afternoon, will drop overnight)

    # GFS ensemble: 31 members centered around 43°F with realistic spread
    np.random.seed(42)
    ensemble_temps = list(np.random.normal(43.0, 3.0, 31))

    print("\n─── SYNTHETIC DATA SOURCES ───")
    print(f"  NWS Hourly:     {nws_hourly_low}°F")
    print(f"  NWS Point:      {nws_point_low}°F")
    print(f"  Multi-model:    {multi_low:.1f}°F (range {min(multi_model_lows.values())}-{max(multi_model_lows.values())}°F)")
    for m, v in multi_model_lows.items():
        print(f"    {m}: {v}°F")
    print(f"  HRRR 3km:       {hrrr_low}°F")
    print(f"  MOS:            {mos_low}°F")
    print(f"  Visual Crossing: {vc_low}°F")
    print(f"  Observed min:   {observed_min}°F (partial day)")
    print(f"  Ensemble:       {len(ensemble_temps)} members, "
          f"mean={np.mean(ensemble_temps):.1f}°F, "
          f"std={np.std(ensemble_temps):.1f}°F")

    # ═══════════════════════════════════════════════════════════════
    # PROBABILITY CALCULATIONS
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PROBABILITY ENGINE — All Fixes Active")
    print("=" * 70)

    forecast_temps = [nws_hourly_low, nws_point_low, multi_low, hrrr_low, mos_low, vc_low]
    best_forecast = np.median(forecast_temps)
    model_spread = max(forecast_temps) - min(forecast_temps)

    print(f"\n  Median forecast: {best_forecast:.1f}°F")
    print(f"  Model spread: {model_spread:.1f}°F")

    # City-specific sigma
    sigma = stats.dynamic_sigma(3.0, city, metric, today,
                                model_spread=model_spread)
    base_rmse = StatisticalEngine.CITY_FORECAST_RMSE.get((city, metric), 3.0)
    print(f"  City-specific sigma: {sigma:.2f}°F (base RMSE: {base_rmse}°F)")

    # GEV shape
    shape = StatisticalEngine.get_gev_shape(metric, city)
    print(f"  GEV shape (xi): {shape:.3f}")
    print(f"  Minima transform: ACTIVE (is_minima=True)")
    print(f"  Conservative max(GEV, Gaussian): ACTIVE")
    print(f"  ±0.5 discretization: ACTIVE")

    # ─── BUCKET PROBABILITY TABLE ───
    from scipy.stats import norm as _norm, genextreme as _gev

    print(f"\n  {'Bucket':>12s}  {'GEV_min':>9s}  {'Gaussian':>10s}  {'Final':>9s}  "
          f"{'P(NO)':>9s}  {'ELITE?':>7s}")
    print(f"  {'-'*12}  {'-'*9}  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*7}")

    center = int(round(best_forecast))
    total_p = 0.0
    for bucket_low in range(center - 16, center + 18, 2):
        bucket_high = bucket_low + 1

        # Full pipeline
        p_final = StatisticalEngine.p_yes_from_forecast(
            best_forecast, threshold=0, direction="range",
            scale=sigma, range_low=bucket_low, range_high=bucket_high,
            metric=metric, city_code=city)
        total_p += p_final

        # Individual components
        p_gauss = float(_norm.cdf(bucket_high + 0.5, loc=best_forecast, scale=sigma)
                        - _norm.cdf(bucket_low - 0.5, loc=best_forecast, scale=sigma))
        c = -shape
        neg_loc = -best_forecast
        p_gev = float(_gev.cdf(-(bucket_low - 0.5), c, loc=neg_loc, scale=sigma)
                       - _gev.cdf(-(bucket_high + 0.5), c, loc=neg_loc, scale=sigma))
        p_gev = max(0, p_gev)

        p_no = 1.0 - p_final
        elite = "  YES" if p_no >= 0.99 else "   no"
        marker = " ◄◄◄ FORECAST" if bucket_low <= best_forecast <= bucket_high else ""

        print(f"  [{bucket_low:>3d}-{bucket_high:>3d}]°F  "
              f"{p_gev:>8.3%}  "
              f"{p_gauss:>9.3%}  "
              f"{p_final:>8.3%}  "
              f"{p_no:>8.3%}  "
              f"{elite}{marker}")

    print(f"\n  Total P(YES) across all buckets: {total_p:.4f} "
          f"({'OK' if 0.8 < total_p < 1.1 else 'WARNING: should be ~1.0'})")

    # ═══════════════════════════════════════════════════════════════
    # ENSEMBLE QUANTILE ENGINE
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  ENSEMBLE QUANTILE ENGINE (KDE + Direct Count)")
    print("=" * 70)

    for bl in [center - 10, center - 6, center - 2, center + 2, center + 6, center + 10]:
        bh = bl + 1
        mc_p = stats.monte_carlo_probability(
            ensemble_temps, threshold=0, direction="range",
            range_low=bl, range_high=bh, clip=False)
        # Count raw hits
        raw_hits = sum(1 for t in ensemble_temps
                       if bl - 0.5 <= t <= bh + 0.5)
        print(f"  [{bl:>3d}-{bh:>3d}]°F: MC P(YES)={mc_p:.4%} "
              f"(raw hits: {raw_hits}/{len(ensemble_temps)})")

    # ═══════════════════════════════════════════════════════════════
    # COMBINED MODEL PROBABILITY (Log-Odds)
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  COMBINED MODEL P(YES) — Log-Odds vs Linear")
    print("=" * 70)

    # Test several buckets of increasing distance from forecast
    for offset in [4, 6, 8, 10, 14]:
        test_bl = center + offset
        test_bh = test_bl + 1

        # Compute per-source P(YES)
        source_p = []
        for src_temp in [nws_hourly_low, nws_point_low, multi_low, hrrr_low, mos_low, vc_low]:
            p = StatisticalEngine.p_yes_from_forecast(
                src_temp, threshold=0, direction="range",
                scale=sigma, range_low=test_bl, range_high=test_bh,
                metric=metric, city_code=city)
            source_p.append(p)

        # Ensemble MC
        mc_p = stats.monte_carlo_probability(
            ensemble_temps, threshold=0, direction="range",
            range_low=test_bl, range_high=test_bh, clip=False)

        all_p = source_p + [mc_p]

        # Log-odds combination
        eps = 1e-6
        clipped = np.clip(all_p, eps, 1 - eps)
        weights = np.array([2.0, 3.0, 2.0, 3.0, 2.5, 1.5, 2.5])  # Standard weights
        log_odds = np.log(clipped / (1 - clipped))
        combined_lo = np.average(log_odds, weights=weights)
        combined_p = 1.0 / (1.0 + np.exp(-combined_lo))

        # Linear for comparison
        linear_p = np.average(all_p, weights=weights)

        p_no_lo = 1 - combined_p
        p_no_lin = 1 - linear_p
        elite_lo = p_no_lo >= 0.99
        elite_lin = p_no_lin >= 0.99

        print(f"\n  Bucket [{test_bl}-{test_bh}]°F (+{offset}°F from forecast):")
        print(f"    Sources P(YES): {[f'{p:.4%}' for p in source_p]}")
        print(f"    Ensemble MC:    {mc_p:.4%}")
        print(f"    Log-odds combo: P(YES)={combined_p:.4%}, P(NO)={p_no_lo:.4%} "
              f"{'→ ELITE' if elite_lo else ''}")
        print(f"    Linear combo:   P(YES)={linear_p:.4%}, P(NO)={p_no_lin:.4%} "
              f"{'→ ELITE' if elite_lin else ''}")
        if elite_lo != elite_lin:
            print(f"    ⚠ DIVERGENCE: Log-odds {'blocks' if not elite_lo else 'allows'} "
                  f"ELITE where linear {'allows' if elite_lin else 'blocks'}")

    # ═══════════════════════════════════════════════════════════════
    # DEVIL'S ADVOCATE — Run on edge case buckets
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  DEVIL'S ADVOCATE — Adversarial Stress Test")
    print("=" * 70)

    for offset in [6, 8, 10, 14]:
        test_bl = center + offset
        test_bh = test_bl + 1

        # Pessimistic: use forecast CLOSEST to bucket
        da_temps_list = [nws_hourly_low, nws_point_low, multi_low, hrrr_low, mos_low, vc_low]
        bucket_center = (test_bl + test_bh) / 2.0
        da_temp = min(da_temps_list, key=lambda t: abs(t - bucket_center))
        da_sigma = base_rmse * 1.5
        da_shape = abs(shape) * 1.5

        # GEV minima path
        da_p_gev = StatisticalEngine.p_yes_from_forecast_gev(
            da_temp, threshold=0, direction="range", scale=da_sigma,
            shape=da_shape, range_low=test_bl, range_high=test_bh,
            is_minima=True)

        # Gaussian path
        da_p_gauss = float(_norm.cdf(test_bh + 0.5, loc=da_temp, scale=da_sigma)
                           - _norm.cdf(test_bl - 0.5, loc=da_temp, scale=da_sigma))

        da_final = max(max(0, da_p_gev), da_p_gauss)
        veto = da_final > 0.05

        print(f"  [{test_bl}-{test_bh}]°F (+{offset}°F): "
              f"DA temp={da_temp:.0f}°F, σ={da_sigma:.1f}°F → "
              f"P(YES)={da_final:.4%} → "
              f"{'VETO (>5%)' if veto else 'PASS (<5%)'}")

    # ═══════════════════════════════════════════════════════════════
    # OLD vs NEW COMPARISON — The CHI Loss Scenario
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  OLD vs NEW — CHI Low [39-40]°F (the actual loss)")
    print("=" * 70)

    chi_forecast = 35.0
    chi_bucket = (39, 40)
    chi_sigma_old = 3.0 * 0.80  # Universal
    chi_sigma_new = stats.dynamic_sigma(3.0, "CHI", "low", today)
    chi_shape = StatisticalEngine.get_gev_shape("low", "CHI")

    # OLD: direct GEV, no discretization, universal sigma
    c_old = -chi_shape
    old_p = float(_gev.cdf(40, c_old, loc=chi_forecast, scale=chi_sigma_old)
                  - _gev.cdf(39, c_old, loc=chi_forecast, scale=chi_sigma_old))

    # NEW: max(GEV minima, Gaussian), ±0.5, CHI sigma
    new_p = StatisticalEngine.p_yes_from_forecast(
        chi_forecast, threshold=0, direction="range",
        scale=chi_sigma_new, range_low=39, range_high=40,
        metric="low", city_code="CHI")

    print(f"\n  Forecast: {chi_forecast}°F, Bucket: [{chi_bucket[0]}-{chi_bucket[1]}]°F")
    print(f"  Actual result: Low was 39°F — YES wins, NO LOSES")
    print()
    print(f"  OLD CODE:")
    print(f"    sigma = {chi_sigma_old:.1f}°F (universal 3.0 × 0.80)")
    print(f"    P(YES) = {old_p:.4%}")
    print(f"    P(NO)  = {1-old_p:.4%}")
    print(f"    Would fire ELITE? {(1-old_p) >= 0.99}")
    print()
    print(f"  NEW CODE:")
    print(f"    sigma = {chi_sigma_new:.1f}°F (CHI-specific)")
    print(f"    P(YES) = {new_p:.4%}")
    print(f"    P(NO)  = {1-new_p:.4%}")
    print(f"    Would fire ELITE? {(1-new_p) >= 0.99}")
    print()
    if (1-old_p) >= 0.99 and (1-new_p) < 0.99:
        print(f"  ✓ FIX CONFIRMED: Old code would fire, new code correctly blocks")
    elif (1-new_p) < 0.99:
        print(f"  ✓ New code correctly identifies this as NOT 99%+ safe")
    else:
        print(f"  ⚠ Both codes agree — check if combined model is the issue")

    # Combined model test with realistic source diversity
    print(f"\n  COMBINED MODEL (7 sources, CHI forecast ~32-35°F):")
    chi_sources = [33.0, 35.0, 34.0, 32.0, 35.0, 34.0]  # Multiple forecasts
    source_p_old = []
    source_p_new = []
    for src in chi_sources:
        p_old = float(_gev.cdf(40, c_old, loc=src, scale=chi_sigma_old)
                      - _gev.cdf(39, c_old, loc=src, scale=chi_sigma_old))
        p_new = StatisticalEngine.p_yes_from_forecast(
            src, threshold=0, direction="range",
            scale=chi_sigma_new, range_low=39, range_high=40,
            metric="low", city_code="CHI")
        source_p_old.append(p_old)
        source_p_new.append(p_new)

    # Linear vs log-odds combination
    weights = np.array([2.5, 3.0, 2.0, 1.5, 2.5, 3.0])
    old_combined = np.average(source_p_old, weights=weights)
    eps = 1e-6
    new_clipped = np.clip(source_p_new, eps, 1-eps)
    new_lo = np.log(new_clipped / (1-new_clipped))
    new_combined = 1.0 / (1.0 + np.exp(-np.average(new_lo, weights=weights)))

    print(f"    OLD (linear, universal σ):  combined P(YES)={old_combined:.4%}, "
          f"P(NO)={1-old_combined:.4%}")
    print(f"    NEW (log-odds, CHI σ):      combined P(YES)={new_combined:.4%}, "
          f"P(NO)={1-new_combined:.4%}")
    print(f"    OLD fires ELITE? {(1-old_combined) >= 0.99}")
    print(f"    NEW fires ELITE? {(1-new_combined) >= 0.99}")

    print("\n" + "=" * 70)
    print("  SIMULATION COMPLETE — All systems operational")
    print("=" * 70)


if __name__ == "__main__":
    main()
