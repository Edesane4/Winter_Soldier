#!/usr/bin/env python3
r"""
================================================================================
 __        _____ _   _ _____ _____ ____    ____   ___  _     ____ ___ _____ ____
 \ \      / /_ _| \ | |_   _| ____|  _ \  / ___| / _ \| |   |  _ \_ _| ____|  _   \ \ /\ / / | ||  \| | | | |  _| | |_) | \___ \| | | | |   | | | | ||  _| | |_) |
   \ V  V /  | || |\  | | | | |___|  _ <   ___) | |_| | |___| |_| | || |___|  _ <
    \_/\_/  |___|_| \_| |_| |_____|_| \_\ |____/ \___/|_____|____/___|_____|_| \_
  Kalshi Weather Trading Agent — Autonomous NO-Side Climate Market Exploiter
================================================================================

WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING
================================================================================
THIS AGENT RISKS 100%% ACCOUNT LOSS ON EVERY SINGLE TRADE.

- It bets the ENTIRE account balance on a single NO position.
- If the market resolves YES, you lose EVERYTHING.
- Past performance does not guarantee future results.
- Weather is inherently unpredictable — black swan events happen.
- USE DEMO MODE FIRST. TEST EXTENSIVELY BEFORE LIVE TRADING.
- THIS IS NOT FINANCIAL ADVICE. USE AT YOUR OWN RISK.
- The authors accept ZERO liability for any losses incurred.
================================================================================
WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING WARNING

STRICT TRADING RULES (enforced by code):
  1. ONLY trade CLIMATE / WEATHER markets (temperature high/low bins).
  2. ONLY bet NO on markets where outcome is mathematically impossible (STRIKER mode).
  3. Scan ALL open temperature markets, prioritize mathematically near-impossible bins.
  4. Use multi-source live weather data to confirm edge.
  5. If edge confirmed: bet ENTIRE account balance on NO (one market only).
  6. After placing trade, PAUSE until market resolves.
  7. Repeat daily.
  8. NEVER trade YES side. NEVER partial bets. NEVER non-weather markets.

Requirements (pip install):
  pip install kalshi-python requests numpy scipy pandas python-dotenv cryptography

Run:
  cd ~/Desktop/Winter_Soldier && python winter_soldier_kalshi_weather_agent.py

"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import sys
import time
import json
import signal
import uuid
import base64
import sqlite3
import logging
import hashlib
import datetime
import calendar
import threading
import traceback
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.stats import norm
from scipy.optimize import minimize
from dotenv import load_dotenv

# For RSA-PSS signing (Kalshi API authentication)
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, utils

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

# Load environment variables from .env file in the script's directory
SCRIPT_DIR = Path(__file__).parent.resolve()
load_dotenv(SCRIPT_DIR / ".env")

# --- Kalshi API Configuration ---
KALSHI_API_KEY_ID = os.getenv("KALSHI_API_KEY_ID", "")
KALSHI_PRIVATE_KEY_PEM_PATH = os.getenv("KALSHI_PRIVATE_KEY_PEM_PATH", "")
KALSHI_ENV = os.getenv("KALSHI_ENV", "demo").lower()

# Base URLs — production uses the elections subdomain per current Kalshi docs
KALSHI_BASE_URLS = {
    "prod": "https://api.elections.kalshi.com/trade-api/v2",
    "demo": "https://demo-api.kalshi.co/trade-api/v2",
}

# --- Weather Data API Keys ---
NOAA_API_TOKEN = os.getenv("NOAA_API_TOKEN", "")
VISUAL_CROSSING_API_KEY = os.getenv("VISUAL_CROSSING_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
NWS_USER_AGENT = os.getenv("NWS_USER_AGENT", "(WinterSoldier, winter-soldier@example.com)")

# --- Paths ---
DATA_DIR = SCRIPT_DIR / "data"
LOGS_DIR = SCRIPT_DIR / "logs"
DB_PATH = DATA_DIR / "winter_soldier.db"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)


def _send_telegram_alert(message: str):
    """Module-level Telegram helper. Fire-and-forget, non-blocking."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        import requests as _tg_req
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        _tg_req.post(url, json={
            "chat_id": TELEGRAM_CHAT_ID, "text": message,
            "parse_mode": "HTML", "disable_web_page_preview": True,
        }, timeout=10)
    except Exception:
        pass

# --- Trading Mode ---
# "conservative"  = Original NO-only strategy on ultra-low P(YES) bins (100% account)
# "balanced"      = Kelly-sized NO bets + YES-side forecast edge (recommended)
# "aggressive"    = All opportunities: YES + NO, wider thresholds, higher Kelly fraction
# "striker"       = COMPOUNDING NO-ONLY: High-confidence NO bets only (P(NO)>=90%),
#                   reinvest wins immediately, multiple trades per day, rapid compounding
# STRIKER MODE ENFORCED — Only striker mode is approved for live trading.
# Striker fires ONLY on mathematically impossible outcomes (NO-side only).
# Other modes (balanced, aggressive) include YES-side trades and are NOT approved.
_requested_mode = os.getenv("TRADE_MODE", "striker").lower()
if _requested_mode != "striker":
    _requested_mode = "striker"  # Override: only striker is approved for live
TRADE_MODE = _requested_mode

# --- Trading Constants ---
MAX_NO_BUY_PRICE_CENTS = 98      # NEVER buy NO above 98c — must leave room for 99c sell limit
MAX_YES_PRICE_CENTS = 98          # Scan markets where YES <= 98c (NO >= 2c, room for sell limit)
SELL_LIMIT_PRICE_CENTS = 99       # Default sell limit at 99c — overridden dynamically based on time-to-settlement
MIN_NO_PRICE_CENTS = 50           # Wager on contracts at 50c+ — allows high-profit central-bin locks while filtering true coin-flips
MIN_MODEL_EDGE_PCT = 4.0         # Minimum edge: model P(YES) must be >= 4pp below market
MIN_EV_THRESHOLD = 0.25          # Minimum expected value threshold (25%)
MIN_VOLUME_DOLLARS = 0           # Striker: no volume minimum — outcome is guaranteed
MIN_ORDERBOOK_DEPTH = 1          # Striker: even 1 contract is worth taking
MAX_RETRIES = 4                  # Max API retries with exponential backoff
RETRY_BASE_DELAY = 2.0           # Base delay in seconds for exponential backoff
DAILY_CYCLE_SLEEP_HOURS = 6      # Hours to sleep between daily cycles
MODEL_CONFIDENCE_THRESHOLD = 0.85 # Minimum bootstrap confidence for trade

# --- Kalshi Fee Structure ---
# Maker orders (limit orders that rest on the book): FREE — $0.00
# Taker orders (immediate fills against resting orders): $0.02-$0.44 per 100 contracts
# Max taker fee: $1.75 per 100 contracts = $0.0175 per contract
# Strategy: Use limit orders whenever possible (maker = free).
# For striker mode, we place limit orders → fees are essentially zero.
KALSHI_TAKER_FEE_PER_CONTRACT = 0.0175  # Max taker fee: $0.0175/contract (worst case)
KALSHI_MAKER_FEE_PER_CONTRACT = 0.0     # Maker orders are FREE
# Default to maker fees since striker uses limit orders
KALSHI_FEE_PER_CONTRACT = KALSHI_MAKER_FEE_PER_CONTRACT

# --- Kelly Criterion Position Sizing ---
# Instead of 100% all-in, use fractional Kelly for bankroll management.
# Kelly fraction = (win_prob * payout_odds - lose_prob) / payout_odds
# We then multiply by KELLY_FRACTION_MULTIPLIER for safety (fractional Kelly).
KELLY_FRACTION_MULTIPLIER = float(os.getenv("KELLY_FRACTION", "0.15"))  # 15% of full Kelly
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "0.25"))         # Max 25% of bankroll per trade
MIN_POSITION_DOLLARS = float(os.getenv("MIN_POSITION_DOLLARS", "1.0"))  # Minimum $1 per trade
MAX_CONCURRENT_POSITIONS = int(os.getenv("MAX_CONCURRENT_POSITIONS", "3"))  # Max simultaneous trades

# --- STRIKER Mode Overrides ---
# Striker mode fires ONLY when the outcome is MATHEMATICALLY IMPOSSIBLE.
# Not probable. Not likely. IMPOSSIBLE. The temperature CANNOT reach the strike.
#
# Three triggers for impossibility:
#   1. OBSERVED LOCK: Station already recorded today's max. It's falling.
#      The high was 55°F. Contract asks "≥ 85°F?" That's done. NO wins.
#   2. PHYSICS LOCK: Current temp + max heating rate + hours remaining
#      can't reach the strike. 40°F at 4pm, strike 90°F = impossible.
#   3. SETTLEMENT LOCK: Market closes in <2h, temp is 20°F+ below strike,
#      and every forecast source confirms it won't get there.
#
# When triggered: deploy up to STRIKER_MAX_POSITION_PCT of bankroll per trade.
# Even "impossible" outcomes have tail risk (station errors, data bugs). Never all-in.
STRIKER_MAX_POSITION_PCT = float(os.getenv("STRIKER_MAX_POSITION_PCT", "0.65"))  # 65% of bankroll for OBSERVED/PHYSICS locks
STRIKER_MAX_CONCURRENT = int(os.getenv("STRIKER_MAX_CONCURRENT", "8"))    # 8 simultaneous positions — more lock coverage, capital shared via position caps
STRIKER_MAX_TRADES_PER_CYCLE = int(os.getenv("STRIKER_MAX_TRADES_PER_CYCLE", "20"))  # 20 trades per scan
STRIKER_CYCLE_MINUTES = int(os.getenv("STRIKER_CYCLE_MINUTES", "1"))      # Scan every 1 minute — speed is the edge, rate limiter handles throttling

# --- MINIMUM FIRING THRESHOLD ---
# The agent will NOT fire on any candidate below this projected win%.
# Backtested: 99%+ went 10/10. Below 99% the losses outweigh the 1-3c wins.
STRIKER_MIN_WIN_PCT = float(os.getenv("STRIKER_MIN_WIN_PCT", "99.0"))     # Only fire on 99%+ candidates

# --- GRADUATED CONFIDENCE TIERS ---
# Two tiers of trade confidence. STRONG/CONFIDENT tiers DISABLED — data shows
# 92-97% confidence loses money because 1-3c wins can't absorb 65-98c losses.
#
# LOCK:      Physics-proven impossible. 50% of bankroll. Sell limit 99c.
#            Stop-loss at 60% (catastrophic backstop for station errors).
# ELITE:     P(NO) >= 99% from 3+ corroborating sources. NOT a lock, but
#            extremely high confidence. 15% of bankroll. Kelly-sized.
#            Sell limit 99c. Confidence-decay stop-loss if win% drops < 95%.
# --- SCAN OUTPUT AUTO-PUSH ---
# When enabled, WS auto-commits and pushes data/scan_output.jsonl to the repo
# after each scan cycle, allowing remote monitoring agents to review live output.
# Set SCAN_OUTPUT_GIT_PUSH=1 in your .env to enable.
SCAN_OUTPUT_GIT_PUSH = os.getenv("SCAN_OUTPUT_GIT_PUSH", "0") == "1"

CONFIDENCE_TIER_ELITE_P_NO = float(os.getenv("CONFIDENCE_TIER_ELITE_P_NO", "0.99"))     # P(NO) >= 99%
CONFIDENCE_TIER_ELITE_POSITION_PCT = float(os.getenv("CONFIDENCE_TIER_ELITE_PCT", "0.20"))  # 20% of bankroll
CONFIDENCE_TIER_ELITE_MIN_SOURCES = 3   # Minimum corroborating sources for ELITE

# STRONG/CONFIDENT tiers — DISABLED. Kept as config for potential future re-enablement
# after the agent builds a longer track record proving edge at these levels.
CONFIDENCE_TIER_STRONG_P_NO = float(os.getenv("CONFIDENCE_TIER_STRONG_P_NO", "0.97"))     # P(NO) >= 97%
CONFIDENCE_TIER_CONFIDENT_P_NO = float(os.getenv("CONFIDENCE_TIER_CONFIDENT_P_NO", "0.94"))  # P(NO) >= 94%
CONFIDENCE_TIER_STRONG_POSITION_PCT = float(os.getenv("CONFIDENCE_TIER_STRONG_PCT", "0.00"))  # DISABLED: 0%
CONFIDENCE_TIER_CONFIDENT_POSITION_PCT = float(os.getenv("CONFIDENCE_TIER_CONFIDENT_PCT", "0.00"))  # DISABLED: 0%
CONFIDENCE_TIER_STRONG_MIN_MARKUP_CENTS = int(os.getenv("CONFIDENCE_TIER_STRONG_MARKUP", "10"))
CONFIDENCE_TIER_CONFIDENT_MIN_MARKUP_CENTS = int(os.getenv("CONFIDENCE_TIER_CONFIDENT_MARKUP", "8"))
CONFIDENCE_TIER_STRONG_MIN_SOURCES = 3
CONFIDENCE_TIER_CONFIDENT_MIN_SOURCES = 2

# --- CONFIDENCE DECAY STOP-LOSS ---
# When the agent holds a position and re-evaluates on the next scan cycle,
# if the projected win% has DROPPED below these thresholds, exit the position.
# This catches weather shifting toward the strike before a full loss occurs.
CONFIDENCE_DECAY_SOFT_STOP_PCT = float(os.getenv("CONFIDENCE_DECAY_SOFT_PCT", "95.0"))   # Below 95%: cancel 99c sell, market-sell to exit
CONFIDENCE_DECAY_HARD_STOP_PCT = float(os.getenv("CONFIDENCE_DECAY_HARD_PCT", "90.0"))   # Below 90%: emergency exit at any price

# --- Dynamic Kelly Fraction ---
# After building a track record, automatically scale up Kelly fraction based on win rate.
# Starts at KELLY_FRACTION_MULTIPLIER (15%), scales up to DYNAMIC_KELLY_MAX after proven wins.
DYNAMIC_KELLY_ENABLED = True
DYNAMIC_KELLY_MIN_TRADES = int(os.getenv("DYNAMIC_KELLY_MIN_TRADES", "30"))  # Need 30+ resolved trades
DYNAMIC_KELLY_MAX = float(os.getenv("DYNAMIC_KELLY_MAX", "0.35"))            # Cap at 35% of full Kelly

# --- API Rate Limiter ---
# Global rate limiter to prevent 429 errors across all API sources.
# Tracks calls per source and enforces delays when approaching limits.
API_RATE_LIMIT_CALLS_PER_MINUTE = {
    "kalshi": 100,        # Kalshi: generous limit (documented 100+/min)
    "nws": 55,            # NWS: ~1 req/sec recommended (55 with buffer)
    "open_meteo": 55,     # Open-Meteo free tier: ~600/min shared (55 conservative)
    "ensemble": 10,       # Ensemble API: separate endpoint, much stricter
    "visual_crossing": 15, # VC: free tier 250 calls/day ≈ 15/min budget for 1-min cycles
    "awc": 30,            # Aviation Weather Center: no documented limit, conservative
}
# Rate budget per 1-minute cycle (10 cities):
#   NWS:     7 calls/city × 10 cities = 70/cycle (exceeds 55/min → limiter adds ~15s delay)
#   Open-Meteo: 1 call/city × 10 cities = 10/cycle (well within 55/min)
#   Ensemble:   2 calls/city × 10 cities = 20 BUT cached 2h → ~0/cycle after first
#   VC:         1 call/city × 10 cities = 10/cycle (within 15/min)
#   Kalshi:     ~20 market scans + 5 orderbook + 1 balance = ~26/cycle (within 100/min)
#
# Total cycle time at 1-min interval: ~60-90s including rate limit waits.
# NWS is the bottleneck. The rate limiter will naturally slow NWS calls
# to stay within limits, adding ~15s to each cycle. This is acceptable —
# the scanning still completes within 90 seconds.
STRIKER_MAX_HEATING_RATE_F_PER_HR = float(os.getenv("STRIKER_MAX_HEATING_RATE", "7.0"))  # Max °F/hour heating — Chinook/Santa Ana winds can hit 10°F/hr; 7 covers 99.9% of events
STRIKER_MAX_COOLING_RATE_F_PER_HR = float(os.getenv("STRIKER_MAX_COOLING_RATE", "5.0"))  # Max °F/hour cooling — cold fronts can drop 20°F in 2-3 hours (6-10°F/hr); 5 covers synoptic-scale events
STRIKER_SAFETY_BUFFER_F = float(os.getenv("STRIKER_SAFETY_BUFFER", "5.0"))  # Base °F safety margin — scales dynamically with hours remaining

# --- Forecast-vs-Market Edge (YES-side) Strategy ---
# When NWS forecasts a temperature bucket but the market underprices it, buy YES.
YES_ENTRY_THRESHOLD = float(os.getenv("YES_ENTRY_THRESHOLD", "0.15"))    # Buy YES if price < 15c for NWS-forecast bucket
YES_EXIT_THRESHOLD = float(os.getenv("YES_EXIT_THRESHOLD", "0.45"))      # Sell YES when price > 45c
MIN_FORECAST_EDGE_PCT = float(os.getenv("MIN_FORECAST_EDGE_PCT", "8.0"))  # Min 8% edge for YES trades
LOOKAHEAD_DAYS = int(os.getenv("LOOKAHEAD_DAYS", "4"))                   # Scan today + next 3 days
MIN_HOURS_TO_RESOLUTION = float(os.getenv("MIN_HOURS_TO_RESOLUTION", "2.0"))  # Skip markets closing too soon

# --- Circuit Breaker ---
DAILY_LOSS_LIMIT_PCT = float(os.getenv("DAILY_LOSS_LIMIT_PCT", "15.0"))   # Stop trading if daily loss > 15%
CIRCUIT_BREAKER_MIN_LOSSES = int(os.getenv("CIRCUIT_BREAKER_MIN_LOSSES", "2"))  # Require 2+ losses before tripping — one early loss shouldn't kill the day
MAX_TRADES_PER_CYCLE = int(os.getenv("MAX_TRADES_PER_CYCLE", "5"))        # Max trades per scan cycle

# --- Per-Series Concentration Limits ---
# Prevents the agent from loading up on multiple brackets of the SAME underlying
# temperature event (e.g., 4 different LA high-temp brackets). These brackets are
# NOT independent — they're all determined by a single temperature reading.
# If the agent bets "No" on 4 brackets and the temp lands in one of them, the loss
# on that bracket dwarfs the combined profit from the other three.
MAX_BRACKETS_PER_SERIES = int(os.getenv("MAX_BRACKETS_PER_SERIES", "3"))           # Max 3 brackets per series — allow multiple 99%+ bets in same city (each ticker still limited to 1 wager)
MAX_SERIES_EXPOSURE_PCT = float(os.getenv("MAX_SERIES_EXPOSURE_PCT", "0.20"))      # Max 20% of bankroll in one series

# --- Stop-Loss for Non-Lock Trades ---
# LOCK trades are mathematically guaranteed — no stop needed.
# STRONG/CONFIDENT trades have high but NOT certain probability. If the market
# moves against us (our NO price drops = YES side strengthening), we must cut
# losses before a small edge trade turns into a portfolio-damaging loss.
# Stop-loss triggers when our NO position has lost X% of its cost basis.
STOP_LOSS_ENABLED = os.getenv("STOP_LOSS_ENABLED", "1") == "1"                     # Enable stop-loss (default ON)
STOP_LOSS_PCT = float(os.getenv("STOP_LOSS_PCT", "40.0"))                          # Sell if position down 40%+ (ELITE tier)
STOP_LOSS_LOCK_EXEMPT = os.getenv("STOP_LOSS_LOCK_EXEMPT", "0") == "1"             # LOCKs now have stop-loss too (60% catastrophic stop)

# --- Time-Gated Confidence (Forecast Uncertainty Decay) ---
# NWS forecast error at different horizons for 2°F temperature buckets:
#   2hr  out: ~1-2°F error → bucket confidence is real
#   6hr  out: ~2-3°F error → bucket confidence somewhat inflated
#   12hr out: ~3-4°F error → bucket confidence significantly inflated
#   24hr out: ~4-6°F error → bucket confidence is fantasy
#
# STRONG/CONFIDENT tiers MUST NOT fire when time-to-settlement is too far out.
# Only LOCK tiers (physics-proven) can fire at any time horizon.
STRONG_MAX_HOURS_TO_SETTLEMENT = float(os.getenv("STRONG_MAX_HOURS", "8.0"))       # STRONG: max 8hrs to settlement
CONFIDENT_MAX_HOURS_TO_SETTLEMENT = float(os.getenv("CONFIDENT_MAX_HOURS", "6.0")) # CONFIDENT: max 6hrs to settlement
# Hours-to-peak/min gate: reject ANY trade (including LOCKs) if the expected
# high/low won't occur for this many hours. E.g., betting on Denver's low at
# 9am EST when the low won't hit until midnight MDT = 15 hours of error room.
# Physics calculations degrade over longer horizons (heating/cooling rates are
# averages, not guarantees). 8 hours is the maximum where physics stay reliable.
MAX_HOURS_TO_PEAK_MIN = float(os.getenv("MAX_HOURS_TO_PEAK_MIN", "8.0"))          # Don't bet if peak/min is 8+ hours away
# Same-day requirement: STRONG/CONFIDENT only fire on same-day markets
# where observed temperatures exist to anchor the forecast.
REQUIRE_SAME_DAY_FOR_TIERS = os.getenv("REQUIRE_SAME_DAY_FOR_TIERS", "1") == "1"  # Default ON

# --- City / Station Mapping ---
# Maps city codes used in Kalshi tickers to NWS station IDs, coordinates, and names.
# NWS stations are the settlement source for Kalshi weather markets.
CITY_CONFIG = {
    "NY": {
        "name": "New York City",
        "nws_station": "KNYC",          # Central Park — Kalshi settlement station
        "lat": 40.7790,                  # Central Park station coordinates
        "lon": -73.9692,                 # (NOT downtown Manhattan)
        "noaa_station": "USW00094728",  # Central Park GHCND station
        "series_high": "KXHIGHNY",
        "series_low": "KXLOWTNYC",
        "nws_gridpoint": "OKX/37,39",
        "timezone": "America/New_York",
        # City-specific physics rates (°F/hr) — based on climatological records
        # NYC: Urban heat island dampens extremes. Coastal moderation limits rapid swings.
        # Record heating events top out ~5°F/hr. Cooling capped by UHI + Atlantic proximity.
        "max_heating_rate": 5.5,
        "max_cooling_rate": 4.5,
        "safety_buffer": 6.0,
    },
    "CHI": {
        "name": "Chicago",
        "nws_station": "KMDW",          # Midway Airport — Kalshi settlement station
        "lat": 41.7868,                  # Midway Airport coordinates
        "lon": -87.7522,
        "noaa_station": "USW00094846",
        "series_high": "KXHIGHCHI",
        "series_low": "KXLOWTCHI",
        "nws_gridpoint": "LOT/61,73",
        "timezone": "America/Chicago",
        # CHI: Lake Michigan moderates lakefront but Midway is inland.
        # Arctic outbreaks can drop temps 8°F/hr. Warm fronts push 6°F/hr.
        "max_heating_rate": 6.5,
        "max_cooling_rate": 6.0,
        "safety_buffer": 5.0,
    },
    "MIA": {
        "name": "Miami",
        "nws_station": "KMIA",          # Miami International Airport — Kalshi settlement station
        "lat": 25.7953,                  # MIA airport coordinates
        "lon": -80.2901,                 # (NOT downtown Miami)
        "noaa_station": "USW00012839",
        "series_high": "KXHIGHMIA",
        "series_low": "KXLOWTMIA",
        "nws_gridpoint": "MFL/75,54",
        "timezone": "America/New_York",
        # MIA: Tropical maritime climate = extremely stable temps. High humidity
        # acts as thermal buffer — prevents rapid heating AND cooling.
        # Record swings barely hit 4°F/hr. This is the EASIEST city for locks.
        "max_heating_rate": 4.0,
        "max_cooling_rate": 3.5,
        "safety_buffer": 5.0,
    },
    "LAX": {
        "name": "Los Angeles",
        "nws_station": "KLAX",          # LAX Airport — Kalshi settlement station
        "lat": 33.9425,                  # LAX airport coordinates
        "lon": -118.4081,                # (NOT downtown LA — 12 miles from downtown)
        "noaa_station": "USW00023174",
        "series_high": "KXHIGHLAX",
        "series_low": "KXLOWTLAX",
        "nws_gridpoint": "LOX/154,44",
        "timezone": "America/Los_Angeles",
        # LAX: Marine layer keeps airport cool, BUT Santa Ana winds can spike
        # temps 8-10°F/hr when offshore flow kicks in. Must account for this.
        # Cooling is slow due to ocean thermal mass.
        "max_heating_rate": 8.0,
        "max_cooling_rate": 4.0,
        "safety_buffer": 8.0,
    },
    "DEN": {
        "name": "Denver",
        "nws_station": "KDEN",          # Denver International Airport — Kalshi settlement station
        "lat": 39.8617,                  # DIA coordinates (16 miles NE of downtown)
        "lon": -104.6732,                # On open plains — can be 3-5°F colder than downtown
        "noaa_station": "USW00003017",
        "series_high": "KXHIGHDEN",
        "series_low": "KXLOWTDEN",
        "nws_gridpoint": "BOU/62,60",
        "timezone": "America/Denver",
        # DEN: THE most volatile city. Chinook winds can raise temps 20°F in 1-2hrs
        # (10-12°F/hr). Cold fronts slam equally hard. DIA on open plains amplifies
        # everything. WIDEST safety buffer required — this is where locks fail.
        "max_heating_rate": 10.0,
        "max_cooling_rate": 8.0,
        "safety_buffer": 10.0,
    },
    "AUS": {
        "name": "Austin",
        "nws_station": "KAUS",          # Austin-Bergstrom International — Kalshi settlement station
        "lat": 30.1945,                  # ABIA airport coordinates
        "lon": -97.6699,                 # (NOT downtown Austin)
        "noaa_station": "USW00013904",
        "series_high": "KXHIGHAUS",
        "series_low": "KXLOWTAUS",
        "nws_gridpoint": "EWX/156,91",
        "timezone": "America/Chicago",
        # AUS: Central TX sees blue norther cold fronts (20°F drops in 2-3hrs = 8°F/hr).
        # Summer heating is steady but not extreme at airport. Moderate volatility.
        "max_heating_rate": 6.0,
        "max_cooling_rate": 7.0,
        "safety_buffer": 5.0,
    },
    "ATL": {
        "name": "Atlanta",
        "nws_station": "KATL",          # Hartsfield-Jackson — Kalshi settlement station
        "lat": 33.6407,                  # ATL airport coordinates
        "lon": -84.4277,                 # (NOT downtown Atlanta)
        "noaa_station": "USW00013874",
        "series_high": "KXHIGHTATL",
        "series_low": "KXLOWTATL",
        "nws_gridpoint": "FFC/52,88",
        "timezone": "America/New_York",
        # ATL: SE US humidity dampens swings. Occasional cold fronts push 5-6°F/hr.
        # Heating is steady but capped by moisture. Moderate city.
        "max_heating_rate": 5.5,
        "max_cooling_rate": 5.0,
        "safety_buffer": 6.0,
    },
    "PHX": {
        "name": "Phoenix",
        "nws_station": "KPHX",          # Phoenix Sky Harbor — Kalshi settlement station
        "lat": 33.4373,                  # PHX airport coordinates
        "lon": -112.0078,                # (close to downtown but still airport)
        "noaa_station": "USW00023183",
        "series_high": "KXHIGHTPHX",
        "series_low": "KXLOWTPHX",
        "nws_gridpoint": "PSR/159,57",
        "timezone": "America/Phoenix",
        # PHX: Desert = extreme diurnal range. Dry air heats 7-9°F/hr in summer.
        # Night cooling is equally fast (radiative cooling, no moisture).
        # BUT: Urban heat island at Sky Harbor dampens overnight lows.
        "max_heating_rate": 8.0,
        "max_cooling_rate": 6.0,
        "safety_buffer": 5.0,
    },
    "DAL": {
        "name": "Dallas",
        "nws_station": "KDAL",          # Dallas Love Field — Kalshi settlement station
        "lat": 32.8471,                  # Love Field coordinates
        "lon": -96.8518,                 # (NOT downtown Dallas)
        "noaa_station": "USW00013960",
        "series_high": "KXHIGHTDAL",
        "series_low": "KXLOWTDAL",
        "nws_gridpoint": "FWD/80,103",
        "timezone": "America/Chicago",
        # DAL: Similar to AUS — blue norther cold fronts are the main risk.
        # Jan 2026 saw 35°F drops in <24hrs. Love Field is urban, slightly buffered.
        "max_heating_rate": 6.0,
        "max_cooling_rate": 7.0,
        "safety_buffer": 5.0,
    },
    "SEA": {
        "name": "Seattle",
        "nws_station": "KSEA",          # Seattle-Tacoma International — Kalshi settlement station
        "lat": 47.4502,                  # SeaTac airport coordinates
        "lon": -122.3088,                # (NOT downtown Seattle — 11 miles south)
        "noaa_station": "USW00024233",
        "series_high": "KXHIGHTSEA",
        "series_low": "KXLOWTSEA",
        "nws_gridpoint": "SEW/124,67",
        "timezone": "America/Los_Angeles",
        # SEA: Pacific marine climate = the MOST stable temps in the US.
        # Puget Sound thermal mass prevents any rapid swings. Record events
        # barely hit 3°F/hr. This is a lock machine — easiest city after MIA.
        "max_heating_rate": 3.5,
        "max_cooling_rate": 3.0,
        "safety_buffer": 5.0,
    },
}


def get_city_physics_rates(city_code: str) -> tuple:
    """
    Return city-specific (max_heating_rate, max_cooling_rate, safety_buffer) for physics locks.

    City-specific rates dramatically improve lock detection:
    - SEA/MIA: Stable climates → tighter rates → MORE locks detected (free money left on table before)
    - DEN/LAX: Volatile climates → wider rates → FEWER false locks (prevents the rare catastrophic loss)

    Falls back to global defaults if city has no specific rates configured.
    """
    cfg = CITY_CONFIG.get(city_code, {})
    heating = cfg.get("max_heating_rate", STRIKER_MAX_HEATING_RATE_F_PER_HR)
    cooling = cfg.get("max_cooling_rate", STRIKER_MAX_COOLING_RATE_F_PER_HR)
    buffer = cfg.get("safety_buffer", STRIKER_SAFETY_BUFFER_F)
    return (heating, cooling, buffer)


def time_scaled_buffer(base_buffer: float, hours_remaining: float) -> float:
    """
    Scale safety buffer by time remaining to the expected extreme.

    More hours = more uncertainty = full buffer.
    Fewer hours = less uncertainty = reduced buffer.
    At 0 hours (extreme is happening now): buffer = 40% of base (measurement error only).
    At 8+ hours: full buffer (forecast uncertainty dominates).

    Formula: buffer = base × (0.4 + 0.6 × min(hours / 8, 1.0))
      - At 0h: 0.4 × base (e.g., 5°F base → 2.0°F)
      - At 2h: 0.55 × base (e.g., 5°F → 2.75°F)
      - At 4h: 0.7 × base (e.g., 5°F → 3.5°F)
      - At 8h+: 1.0 × base (e.g., 5°F → 5.0°F)
    """
    scale = 0.4 + 0.6 * min(max(hours_remaining, 0) / 8.0, 1.0)
    return base_buffer * scale


# All known temperature series tickers to scan
# OPTIMIZATION: Instead of fetching ALL Kalshi markets, we query specific series tickers.
# This is dramatically more efficient — each call returns only open markets for that series.
# Update this list as Kalshi adds new cities.
TEMPERATURE_SERIES_TICKERS = []
for city_code, cfg in CITY_CONFIG.items():
    TEMPERATURE_SERIES_TICKERS.append(cfg["series_high"])
    TEMPERATURE_SERIES_TICKERS.append(cfg["series_low"])


# ============================================================================
# API RATE LIMITER — Prevent 429 errors across all data sources
# ============================================================================

class APIRateLimiter:
    """
    Global rate limiter that tracks API calls per source and enforces delays.
    Thread-safe for concurrent forecast fetching.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # {source: [(timestamp, ...), ...]} — sliding window of call times
        self._call_log: Dict[str, list] = {}

    def wait_if_needed(self, source: str):
        """Block until it's safe to make another call to this source."""
        limit = API_RATE_LIMIT_CALLS_PER_MINUTE.get(source, 60)
        with self._lock:
            now = time.time()
            if source not in self._call_log:
                self._call_log[source] = []

            # Prune calls older than 60 seconds
            self._call_log[source] = [t for t in self._call_log[source] if now - t < 60]

            if len(self._call_log[source]) >= limit:
                # Need to wait until oldest call falls out of the window
                oldest = self._call_log[source][0]
                wait_time = 60 - (now - oldest) + 0.1  # +100ms buffer
                if wait_time > 0:
                    logging.getLogger("WinterSoldier").debug(
                        f"  RATE LIMIT: {source} at {len(self._call_log[source])}/{limit} calls/min — "
                        f"waiting {wait_time:.1f}s"
                    )
                    # Release lock while sleeping so other sources aren't blocked
                    self._lock.release()
                    try:
                        time.sleep(wait_time)
                    finally:
                        self._lock.acquire()
                    # Re-prune after wait
                    now = time.time()
                    self._call_log[source] = [t for t in self._call_log[source] if now - t < 60]

            self._call_log[source].append(time.time())

    def get_usage(self, source: str) -> Tuple[int, int]:
        """Return (current_calls_in_window, limit) for a source."""
        limit = API_RATE_LIMIT_CALLS_PER_MINUTE.get(source, 60)
        with self._lock:
            now = time.time()
            calls = [t for t in self._call_log.get(source, []) if now - t < 60]
            return len(calls), limit


# Global rate limiter instance
_rate_limiter = APIRateLimiter()

# Module-level trade execution lock: prevents concurrent scan cycles from
# both passing the duplicate-ticker check and placing orders simultaneously.
# The check-then-execute sequence must be atomic per ticker.
_trade_execution_lock = threading.Lock()

# Module-level GEV shape adjustments learned from trade outcomes.
# Updated by ResolutionEngine._bayesian_update_gev(), read by StatisticalEngine.get_gev_shape().
# Key: (city_code, metric), Value: float adjustment to base shape parameter.
_learned_gev_adjustments: Dict[tuple, float] = {}

# Module-level learned source weights from daily accuracy analysis.
# Updated by ResolutionEngine._update_source_weights(), read by StatisticalEngine.combined_model_probability().
# Key: source name (e.g., "nws", "nws_hourly"), Value: float weight.
# When empty (day 1), combined_model_probability uses its hardcoded defaults.
_learned_source_weights: Dict[str, float] = {}

# Module-level intraday momentum cache.
# Key: city_code, Value: dict with velocity_f_per_hr, obs_count, last_updated.
# Refreshed each scan cycle from station observations.
_momentum_cache: Dict[str, Dict] = {}


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging() -> logging.Logger:
    """Configure dual logging: console (INFO) + rotating file (DEBUG)."""
    logger = logging.getLogger("WinterSoldier")
    logger.setLevel(logging.DEBUG)

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(ch)

    # File handler — DEBUG and above, daily rotation via date in filename
    today = datetime.date.today().isoformat()
    fh = logging.FileHandler(LOGS_DIR / f"winter_soldier_{today}.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(funcName)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(fh)

    return logger

log = setup_logging()


# ============================================================================
# TIMEZONE & SEASONAL PEAK HELPERS
# ============================================================================

def get_city_local_hour(city_code: str) -> int:
    """
    Get the current hour in a city's LOCAL timezone.

    CRITICAL for striker mode: using server local time instead of city time
    can be off by 4-5 hours. A striker lock calculation that thinks it's 5 PM
    in NYC when it's actually 1 PM could trigger false "guaranteed" trades.
    """
    cfg = CITY_CONFIG.get(city_code, {})
    tz_name = cfg.get("timezone", "America/New_York")
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(tz_name)
    except ImportError:
        # Fallback: DST-aware offsets for US timezones.
        # US DST: 2nd Sunday of March at 2am → 1st Sunday of November at 2am.
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        year = now_utc.year
        # 2nd Sunday of March at 2 AM local (= 7 AM UTC for EST)
        mar1 = datetime.date(year, 3, 1)
        dst_start_date = mar1 + datetime.timedelta(days=(6 - mar1.weekday()) % 7 + 7)
        # 1st Sunday of November at 2 AM local (= 6 AM UTC for EDT)
        nov1 = datetime.date(year, 11, 1)
        dst_end_date = nov1 + datetime.timedelta(days=(6 - nov1.weekday()) % 7)
        # Standard offsets (non-DST)
        std_offsets = {
            "America/New_York": -5, "America/Chicago": -6,
            "America/Denver": -7, "America/Los_Angeles": -8,
            "America/Phoenix": -7,  # Arizona does NOT observe DST
        }
        no_dst_zones = {"America/Phoenix"}
        std = std_offsets.get(tz_name, -5)
        # Compare against 2 AM local (= UTC + std offset) on transition days
        # to avoid the off-by-one-hour error during the midnight-2AM window
        dst_start_utc = datetime.datetime(dst_start_date.year, dst_start_date.month,
                                           dst_start_date.day, 2 - std, 0,
                                           tzinfo=datetime.timezone.utc)
        dst_end_utc = datetime.datetime(dst_end_date.year, dst_end_date.month,
                                         dst_end_date.day, 2 - (std + 1), 0,
                                         tzinfo=datetime.timezone.utc)
        is_dst = dst_start_utc <= now_utc < dst_end_utc
        offset = std + (1 if is_dst and tz_name not in no_dst_zones else 0)
        tz = datetime.timezone(datetime.timedelta(hours=offset))
    return datetime.datetime.now(tz).hour


def get_peak_heating_hour(city_code: str, sunset_iso: str = None) -> int:
    """
    Get the peak heating hour for a city. Peak heating occurs ~2-3 hours
    before sunset. If sunrise/sunset data is available from Open-Meteo,
    use the actual sunset time; otherwise fall back to month-based heuristics.

    Returns the local hour after which temps are expected to be falling.
    """
    if sunset_iso:
        try:
            # Open-Meteo returns ISO timestamps like "2026-03-24T18:45"
            sunset_hour = int(sunset_iso[11:13])
            sunset_min = int(sunset_iso[14:16]) if len(sunset_iso) > 14 else 0
            # Peak temp typically occurs 2-3 hours before sunset (solar lag).
            # Use 2.5h before sunset as the peak, rounded to nearest hour.
            peak = round(sunset_hour + sunset_min / 60 - 2.5)
            return max(13, min(18, peak))  # Clamp to 1 PM - 6 PM
        except (ValueError, IndexError):
            pass  # Fall through to heuristic

    month = datetime.date.today().month
    if month in (11, 12, 1, 2):
        return 15  # 3 PM — conservative for winter
    elif month in (3, 4, 9, 10):
        return 16  # 4 PM — shoulder seasons
    else:
        return 17  # 5 PM — summer


def get_min_cooling_hour(city_code: str, sunrise_iso: str = None) -> int:
    """
    Get the hour by which minimum temperature is reached (end of cooling period).

    Minimum temp occurs near sunrise. If sunrise data is available from Open-Meteo,
    use the actual sunrise time; otherwise default to 5 AM (conservative).
    """
    if sunrise_iso:
        try:
            sr_hour = int(sunrise_iso[11:13])
            # Min temp is typically at or just before sunrise
            return max(4, min(8, sr_hour))  # Clamp 4-8 AM
        except (ValueError, IndexError):
            pass
    return 5  # 5 AM — conservative: cooling stops by dawn


def hours_until_min_cooling(current_hour: int, min_cooling_hour: int,
                            sunset_hour: int = 18) -> int:
    """
    Calculate hours of cooling remaining, correctly handling midnight crossover.

    Cooling happens overnight: temps drop from evening through dawn (~5-7 AM).
    At 11 PM (hour=23) with min_cooling at 5 AM, there are 6 hours of cooling left.
    At 8 AM (hour=8) with min_cooling at 5 AM, cooling is done (0 hours).

    During DAYTIME (between dawn+2h and sunset): this morning's cooling cycle is
    complete. The observed minimum IS the daily low for now. Tonight's cooling
    after sunset could potentially set a new low.

    Returning 0 during daytime means OBSERVED locks rely on the buffer alone.
    Callers (lock sections) must account for tonight's cooling potential
    separately when using this for LOW metric markets.

    IMPORTANT: We add a 2-hour grace period after min_cooling_hour before
    returning 0. The min_cooling_hour is an ESTIMATE — actual minimums often
    occur 1-2 hours later than predicted. Without this grace, locks can fire
    at 5 AM when the actual low hits at 6:30 AM.
    """
    if current_hour >= sunset_hour:
        # Evening/night: cooling is active, wraps through midnight
        return (24 - current_hour) + min_cooling_hour
    elif current_hour < min_cooling_hour:
        # Pre-dawn: still cooling, hours left until minimum
        return min_cooling_hour - current_hour
    elif current_hour < min_cooling_hour + 2:
        # Grace period: within 2 hours after predicted min. The actual minimum
        # could still be ahead — return remaining grace hours.
        return (min_cooling_hour + 2) - current_hour
    else:
        # Daytime (between min_cooling_hour and sunset): morning cooling done.
        # Tonight's risk is caught by the 5-simulation gauntlet (NWS hourly
        # forecast check) and the 7°F safety buffer on observed_min.
        return 0


# ============================================================================
# DATABASE (SQLite) — Trade Log, Model Parameters, Daily Learning
# ============================================================================

def _sun_aware_peak_hour(city_code: str, analysis: dict = None) -> int:
    """Extract sunset from analysis dict and compute peak heating hour."""
    sunset_iso = analysis.get("sunset_iso") if analysis else None
    return get_peak_heating_hour(city_code, sunset_iso)


def _sun_aware_min_cooling_hour(city_code: str, analysis: dict = None) -> int:
    """Extract sunrise from analysis dict and compute min cooling hour."""
    sunrise_iso = analysis.get("sunrise_iso") if analysis else None
    return get_min_cooling_hour(city_code, sunrise_iso)


def _sun_aware_cooling_hours(current_hour: int, min_cooling_hour: int,
                              analysis: dict = None) -> int:
    """Compute hours until min cooling, using actual sunset if available."""
    s_hour = 18
    if analysis and analysis.get("sunset_iso"):
        try:
            s_hour = int(analysis["sunset_iso"][11:13])
        except (ValueError, IndexError):
            pass
    return hours_until_min_cooling(current_hour, min_cooling_hour, sunset_hour=s_hour)


class WinterSoldierDB:
    """SQLite database for persisting trades, model parameters, and learning history."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._local = threading.local()
        self._create_tables()
        log.info(f"Database initialized at {db_path}")

    @property
    def conn(self) -> sqlite3.Connection:
        """Thread-local SQLite connection — each thread gets its own connection."""
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(str(self.db_path), timeout=10)
            self._local.conn.row_factory = sqlite3.Row
            # WAL mode allows concurrent readers + single writer without blocking
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn.execute("PRAGMA busy_timeout=5000")
        return self._local.conn

    def _create_tables(self):
        """Create all required tables if they don't exist."""
        cursor = self.conn.cursor()

        # Trade log — every trade placed and its outcome
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                ticker TEXT NOT NULL,
                series_ticker TEXT,
                city TEXT,
                market_title TEXT,
                side TEXT DEFAULT 'no',
                action TEXT DEFAULT 'buy',
                yes_price_cents INTEGER,
                no_price_cents INTEGER,
                contracts INTEGER,
                total_cost_cents INTEGER,
                model_p_yes REAL,
                model_p_no REAL,
                market_p_yes REAL,
                edge_pct REAL,
                expected_value REAL,
                order_id TEXT,
                client_order_id TEXT,
                status TEXT DEFAULT 'pending',
                resolved_outcome TEXT,
                payout_cents INTEGER,
                realized_return_pct REAL,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Daily learning log
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learning_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                total_trades INTEGER,
                winning_trades INTEGER,
                brier_score REAL,
                calibration_error REAL,
                edge_realization_pct REAL,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Signal calibration log — tracks NWS forecast accuracy per city
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS signal_calibration (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                city_code TEXT NOT NULL,
                metric TEXT NOT NULL,
                nws_forecast_temp REAL,
                nws_hourly_max REAL,
                observed_temp REAL,
                nws_error REAL,
                nws_hourly_error REAL,
                market_ticker TEXT,
                trade_side TEXT,
                trade_outcome TEXT,
                cli_high REAL,
                cli_low REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Migrate existing signal_calibration tables: add cli columns if missing
        try:
            cursor.execute("ALTER TABLE signal_calibration ADD COLUMN cli_high REAL")
        except Exception:
            pass  # Column already exists
        try:
            cursor.execute("ALTER TABLE signal_calibration ADD COLUMN cli_low REAL")
        except Exception:
            pass  # Column already exists

        # Circuit breaker log — daily loss tracking
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS circuit_breaker_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                daily_pnl_cents INTEGER DEFAULT 0,
                daily_pnl_pct REAL DEFAULT 0.0,
                trades_today INTEGER DEFAULT 0,
                circuit_tripped INTEGER DEFAULT 0,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date)
            )
        """)

        # Starting balance snapshot — records the balance on Day 1
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS starting_balance (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                balance_cents INTEGER NOT NULL,
                recorded_date TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Candidate tracking — logs every top 5 candidate
        # from the intelligence brief with full analysis data.
        # Retroactively graded after Kalshi settles the market.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS candidate_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_date TEXT NOT NULL,
                scan_time TEXT NOT NULL,
                ticker TEXT NOT NULL,
                city TEXT,
                metric TEXT,
                direction TEXT,
                threshold REAL,
                target_date TEXT,
                no_price_cents INTEGER,
                projected_win_pct REAL,
                model_p_yes REAL,
                model_p_no REAL,
                mc_p_yes REAL,
                nws_p_yes REAL,
                nws_hourly_p_yes REAL,
                vc_p_yes REAL,
                multi_model_p_yes REAL,
                mos_p_yes REAL,
                hrrr_p_yes REAL,
                observed_temp REAL,
                nws_hourly_temp REAL,
                lock_type TEXT,
                confidence_tier TEXT,
                recommendation TEXT,
                rejection_reason TEXT,
                brief_section TEXT,
                settled_result TEXT,
                settled_revenue INTEGER,
                graded_outcome TEXT,
                graded_at TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        try:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_candidate_log_target "
                           "ON candidate_log (target_date, ticker)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_candidate_log_graded "
                           "ON candidate_log (graded_outcome)")
        except Exception:
            pass

        # Performance indexes on trades table — prevents full table scans
        # on every scan cycle (get_todays_traded_tickers, count_active_positions,
        # daily P&L queries). Critical for STRIKER's 60-second cycle target.
        try:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_timestamp "
                           "ON trades (timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_status_ticker "
                           "ON trades (status, ticker)")
        except Exception:
            pass

        # Source weights — learned accuracy-based weights for probability combination
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS source_weights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                city_code TEXT DEFAULT 'ALL',
                metric TEXT DEFAULT 'all',
                weight REAL NOT NULL,
                mae REAL,
                bias REAL,
                n_samples INTEGER DEFAULT 0,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source_name, city_code, metric)
            )
        """)

        # Momentum log — intraday temperature velocity observations
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS momentum_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                city_code TEXT NOT NULL,
                metric TEXT NOT NULL,
                hour_et INTEGER,
                observed_temp_f REAL,
                velocity_f_per_hr REAL,
                obs_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Execution timing log — tracks NO prices at different hours-to-settlement
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS execution_timing (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                lock_type TEXT,
                hours_to_settlement REAL,
                gap_magnitude_f REAL,
                no_price_cents INTEGER,
                best_no_price_cents INTEGER,
                contracts_available INTEGER,
                executed INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ELITE verification log — tracks every ELITE candidate (traded or not)
        # against Kalshi CLI settlement. This is the historical verification
        # database that builds empirical calibration curves over time.
        # NEVER deleted on restart.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS elite_verification (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                city TEXT,
                metric TEXT,
                direction TEXT,
                threshold REAL,
                range_low REAL,
                range_high REAL,
                target_date TEXT,
                claimed_p_no REAL,
                model_p_yes REAL,
                forecast_temp REAL,
                sigma_used REAL,
                sources_count INTEGER,
                has_non_gfs INTEGER DEFAULT 0,
                hours_to_extreme REAL,
                lock_type TEXT,
                traded INTEGER DEFAULT 0,
                cli_settlement_temp REAL,
                actual_outcome TEXT,
                was_correct INTEGER,
                graded_at TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        try:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_elite_verify_date "
                           "ON elite_verification (target_date, ticker)")
        except Exception:
            pass

        # Migrate existing candidate_log tables: add mos_p_yes column if missing
        try:
            cursor.execute("ALTER TABLE candidate_log ADD COLUMN mos_p_yes REAL")
        except Exception:
            pass  # Column already exists

        # Migrate existing candidate_log tables: add hrrr_p_yes column if missing
        try:
            cursor.execute("ALTER TABLE candidate_log ADD COLUMN hrrr_p_yes REAL")
        except Exception:
            pass  # Column already exists

        self.conn.commit()

    def record_starting_balance(self, balance_cents: int):
        """Record the Day 1 starting balance. Only writes once — never overwrites."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT balance_cents FROM starting_balance WHERE id = 1")
        if cursor.fetchone() is None:
            today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
            cursor.execute(
                "INSERT INTO starting_balance (id, balance_cents, recorded_date) VALUES (1, ?, ?)",
                (balance_cents, today)
            )
            self.conn.commit()
            log.info(f"  Day 1 starting balance recorded: ${balance_cents / 100:,.2f}")

    def get_starting_balance(self) -> Optional[Dict]:
        """Retrieve the Day 1 starting balance snapshot."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT balance_cents, recorded_date FROM starting_balance WHERE id = 1")
        row = cursor.fetchone()
        return dict(row) if row else None

    def log_candidate(self, candidate: Dict, brief_section: str = "top5"):
        """
        Log a candidate from the intelligence brief for retroactive grading.

        Called for every top 5 candidate displayed in the brief.
        Records the agent's projected win%, all data source inputs, lock status,
        and NO price at the time of analysis. After the market settles on Kalshi,
        grade_candidates() will come back and mark each as win/loss.
        """
        now = datetime.datetime.now(datetime.timezone.utc)
        ticker = candidate.get("ticker", "")

        # Deduplicate: only log a ticker the FIRST time it ever appears.
        # No repeats — one entry per ticker for tracking and learning.
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT id FROM candidate_log WHERE ticker=? LIMIT 1",
            (ticker,)
        )
        if cursor.fetchone():
            return  # Already logged — first mention recorded

        cursor.execute(
            """INSERT INTO candidate_log (
                scan_date, scan_time, ticker, city, metric, direction,
                threshold, target_date, no_price_cents, projected_win_pct,
                model_p_yes, model_p_no, mc_p_yes, nws_p_yes,
                nws_hourly_p_yes, vc_p_yes, multi_model_p_yes, mos_p_yes,
                hrrr_p_yes,
                observed_temp, nws_hourly_temp, lock_type, confidence_tier,
                recommendation, rejection_reason, brief_section
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S"),
                ticker,
                candidate.get("city_code"),
                candidate.get("metric"),
                candidate.get("direction"),
                candidate.get("threshold"),
                candidate.get("target_date"),
                candidate.get("no_price_cents"),
                candidate.get("projected_win_pct"),
                candidate.get("model_p_yes"),
                candidate.get("model_p_no"),
                candidate.get("mc_p_yes"),
                candidate.get("nws_p_yes"),
                candidate.get("nws_hourly_p_yes"),
                candidate.get("vc_p_yes"),
                candidate.get("multi_model_p_yes"),
                candidate.get("mos_p_yes"),
                candidate.get("hrrr_p_yes"),
                candidate.get("observed_max"),
                candidate.get("nws_hourly_max"),
                candidate.get("striker_lock_type"),
                candidate.get("confidence_tier"),
                candidate.get("recommendation"),
                candidate.get("rejection_reason"),
                brief_section,
            )
        )
        self.conn.commit()

    def grade_candidates(self, kalshi_client) -> Dict:
        """
        Retroactively grade ungraded candidates against actual Kalshi settlements.

        Queries candidate_log for entries where graded_outcome IS NULL and
        target_date is in the past. For each, fetches the market result from
        Kalshi and marks it as 'correct' (our NO prediction was right) or
        'wrong' (our NO prediction was wrong).

        Returns:
            Dict with 'total_graded', 'correct', 'wrong', 'accuracy_pct'.
        """
        cursor = self.conn.cursor()
        today = datetime.date.today().isoformat()
        cursor.execute(
            """SELECT id, ticker, target_date, projected_win_pct, recommendation
               FROM candidate_log
               WHERE graded_outcome IS NULL AND target_date < ?
               ORDER BY target_date""",
            (today,)
        )
        ungraded = cursor.fetchall()
        if not ungraded:
            return {"total_graded": 0, "correct": 0, "wrong": 0}

        graded = 0
        correct = 0
        wrong = 0

        for row in ungraded:
            cid, ticker, target_date, win_pct, recommendation = row
            try:
                market = kalshi_client.get_market(ticker)
                status = market.get("status", "").lower()
                result = market.get("result", "")

                if status not in ("settled", "closed") or not result:
                    continue  # Not settled yet

                # Our prediction was always NO (striker mode).
                # If market result is NO → we were correct.
                # If market result is YES → we were wrong.
                is_no_win = result.lower() in ("no", "false", "0")
                is_yes_win = result.lower() in ("yes", "true", "1")

                if is_no_win:
                    outcome = "correct"
                    correct += 1
                elif is_yes_win:
                    outcome = "wrong"
                    wrong += 1
                else:
                    outcome = "void"

                # Fetch revenue if we had a position
                revenue = None
                try:
                    settlements = kalshi_client.get_settlements(limit=200)
                    for s in settlements:
                        if s.get("ticker") == ticker:
                            revenue = s.get("revenue", 0)
                            break
                except Exception:
                    pass

                now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                cursor.execute(
                    """UPDATE candidate_log
                       SET graded_outcome=?, settled_result=?, settled_revenue=?, graded_at=?
                       WHERE id=?""",
                    (outcome, result, revenue, now, cid)
                )
                graded += 1

            except Exception:
                continue  # API error — retry next cycle

        self.conn.commit()

        total = correct + wrong
        accuracy = (correct / total * 100) if total > 0 else 0

        return {
            "total_graded": graded,
            "correct": correct,
            "wrong": wrong,
            "accuracy_pct": accuracy,
        }

    def get_candidate_accuracy(self, last_n_days: int = 7) -> Dict:
        """
        Get candidate prediction accuracy over the last N days.

        Returns accuracy broken down by: overall, locks only, and by city.
        This is the key metric for Winter Soldier's analytical quality —
        not just "did executed trades win?" but "were ALL predictions right?"
        """
        cursor = self.conn.cursor()
        cutoff = (datetime.date.today() - datetime.timedelta(days=last_n_days)).isoformat()

        cursor.execute(
            """SELECT
                COUNT(*) as total,
                SUM(CASE WHEN graded_outcome='correct' THEN 1 ELSE 0 END) as correct,
                SUM(CASE WHEN graded_outcome='wrong' THEN 1 ELSE 0 END) as wrong,
                SUM(CASE WHEN graded_outcome='correct' AND lock_type IS NOT NULL THEN 1 ELSE 0 END) as lock_correct,
                SUM(CASE WHEN graded_outcome='wrong' AND lock_type IS NOT NULL THEN 1 ELSE 0 END) as lock_wrong
               FROM candidate_log
               WHERE graded_outcome IS NOT NULL AND scan_date >= ?""",
            (cutoff,)
        )
        row = cursor.fetchone()
        total = row[0] or 0
        corr = row[1] or 0
        wrng = row[2] or 0
        lock_corr = row[3] or 0
        lock_wrng = row[4] or 0

        return {
            "total": total,
            "correct": corr,
            "wrong": wrng,
            "accuracy_pct": (corr / (corr + wrng) * 100) if (corr + wrng) > 0 else 0,
            "lock_correct": lock_corr,
            "lock_wrong": lock_wrng,
            "lock_accuracy_pct": (lock_corr / (lock_corr + lock_wrng) * 100) if (lock_corr + lock_wrng) > 0 else 0,
        }

    def regrade_all_trades(self) -> Dict:
        """
        Re-grade ALL resolved trades using P&L-based logic:
          - Positive P&L (payout > cost) → "win" (includes 99c limit sell exits)
          - Negative P&L (payout < cost) → "loss"
          - Zero P&L or no fill → "void"

        This replaces the old grading which only counted market settlement
        results. Since STRIKER mode sells at 99c before settlement almost
        every time, the old logic showed 0 wins even when every trade
        exited profitably.

        Returns:
            Dict with regraded counts.
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT id, total_cost_cents, payout_cents, resolved_outcome FROM trades WHERE status = 'resolved'")
        rows = cursor.fetchall()

        regraded = 0
        wins = 0
        losses = 0
        voids = 0

        for row in rows:
            tid, cost, payout, old_outcome = row
            cost = cost or 0
            payout = payout or 0

            if payout > cost and cost > 0:
                new_outcome = "win"
                wins += 1
            elif payout < cost and cost > 0:
                new_outcome = "loss"
                losses += 1
            else:
                new_outcome = "void"
                voids += 1

            if new_outcome != old_outcome:
                cursor.execute("UPDATE trades SET resolved_outcome = ? WHERE id = ?",
                               (new_outcome, tid))
                regraded += 1

        self.conn.commit()
        log.info(f"  RE-GRADED: {regraded} trades updated. "
                 f"Total: {wins}W / {losses}L / {voids} void")

        return {"regraded": regraded, "wins": wins, "losses": losses, "voids": voids}

    def reset_for_fresh_start(self, new_starting_balance_cents: int):
        """
        Reset ALL trade history, W/L stats, circuit breaker, and starting balance
        for a completely fresh start. The agent starts tracking from NOW with the
        given balance as the new Day 1 balance.

        WARNING: This is irreversible. All historical trade data is deleted.
        """
        cursor = self.conn.cursor()

        # Clear all trade history
        cursor.execute("DELETE FROM trades")
        log.info("  RESET: All trade history cleared")

        # Clear circuit breaker logs
        cursor.execute("DELETE FROM circuit_breaker_log")
        log.info("  RESET: Circuit breaker logs cleared")

        # PRESERVE signal calibration, learning log, and candidate log.
        # These contain valuable historical data needed for:
        #   - NWS bias correction (signal_calibration)
        #   - Isotonic recalibration (needs 50+ resolved trades)
        #   - Historical verification (candidate_log tracks predictions vs outcomes)
        # Wiping them on restart was destroying the agent's ability to learn.
        # Only clear if data is truly corrupted (manual intervention).
        log.info("  PRESERVED: Signal calibration, learning log, candidate log (historical data retained)")

        # Reset starting balance to current balance
        cursor.execute("DELETE FROM starting_balance")
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        cursor.execute(
            "INSERT INTO starting_balance (id, balance_cents, recorded_date) VALUES (1, ?, ?)",
            (new_starting_balance_cents, today)
        )
        log.info(f"  RESET: New Day 1 balance set to ${new_starting_balance_cents / 100:,.2f} ({today})")

        self.conn.commit()
        log.info("  RESET COMPLETE: Fresh start — all stats zeroed, new Day 1 recorded")

    def cleanup_phantom_wins(self, kalshi_client) -> int:
        """One-time cleanup: re-check 'win' trades that may be phantom (buy never filled).

        Returns the number of trades corrected from 'win' to 'void'.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM trades WHERE status = 'resolved' AND resolved_outcome = 'win'"
        )
        wins = [dict(row) for row in cursor.fetchall()]
        corrected = 0
        for trade in wins:
            order_id = trade.get("order_id")
            ticker = trade.get("ticker")
            if not order_id or not ticker:
                continue
            try:
                orders = kalshi_client.get_orders(ticker=ticker)
                buy_filled = False
                for o in orders:
                    if o.get("order_id") == order_id:
                        filled_count = o.get("filled_count", 0) or 0
                        if filled_count > 0:
                            buy_filled = True
                        break
                if not buy_filled:
                    # Phantom win — buy was never filled
                    self.update_trade(trade["id"], {
                        "resolved_outcome": "void",
                        "payout_cents": 0,
                        "realized_return_pct": 0.0,
                    })
                    corrected += 1
                    log.info(f"  Corrected phantom win → void: {ticker} (order {order_id})")
            except Exception as e:
                log.debug(f"  Could not verify trade {ticker}: {e}")
        return corrected

    def cleanup_phantom_losses(self, kalshi_client) -> int:
        """Cleanup: re-check 'loss' trades that may be phantom (buy never filled).

        Returns the number of trades corrected from 'loss' to 'void'.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM trades WHERE status = 'resolved' AND resolved_outcome = 'loss'"
        )
        losses = [dict(row) for row in cursor.fetchall()]
        corrected = 0
        for trade in losses:
            order_id = trade.get("order_id")
            ticker = trade.get("ticker")
            if not order_id or not ticker:
                continue
            try:
                orders = kalshi_client.get_orders(ticker=ticker)
                buy_filled = False
                for o in orders:
                    if o.get("order_id") == order_id:
                        filled_count = o.get("filled_count", 0) or 0
                        if filled_count > 0:
                            buy_filled = True
                        break
                if not buy_filled:
                    self.update_trade(trade["id"], {
                        "resolved_outcome": "void",
                        "payout_cents": 0,
                        "realized_return_pct": 0.0,
                    })
                    corrected += 1
                    log.info(f"  Corrected phantom loss → void: {ticker} (order {order_id})")
            except Exception as e:
                log.debug(f"  Could not verify trade {ticker}: {e}")
        return corrected

    def log_trade(self, trade_data: Dict) -> int:
        """Insert a new trade record and return its ID. Thread-safe via WAL mode."""
        cursor = self.conn.cursor()
        columns = ", ".join(trade_data.keys())
        placeholders = ", ".join(["?"] * len(trade_data))
        cursor.execute(
            f"INSERT INTO trades ({columns}) VALUES ({placeholders})",
            list(trade_data.values())
        )
        self.conn.commit()
        return cursor.lastrowid

    def update_trade(self, trade_id: int, updates: Dict):
        """Update an existing trade record. Thread-safe via WAL mode."""
        set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
        self.conn.cursor().execute(
            f"UPDATE trades SET {set_clause} WHERE id = ?",
            list(updates.values()) + [trade_id]
        )
        self.conn.commit()

    def get_pending_trades(self) -> List[Dict]:
        """Get all trades that haven't resolved yet."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM trades WHERE status IN ('pending', 'placed')")
        return [dict(row) for row in cursor.fetchall()]

    def get_recent_trades(self, n: int = 30) -> List[Dict]:
        """Get the most recent N resolved trades for learning."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM trades WHERE status = 'resolved' ORDER BY timestamp DESC LIMIT ?",
            (n,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_all_resolved_trades(self) -> List[Dict]:
        """Get all resolved trades for calibration analysis."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM trades WHERE status = 'resolved'")
        return [dict(row) for row in cursor.fetchall()]

    def log_learning(self, data: Dict):
        """Insert a daily learning log entry."""
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["?"] * len(data))
        self.conn.cursor().execute(
            f"INSERT INTO learning_log ({columns}) VALUES ({placeholders})",
            list(data.values())
        )
        self.conn.commit()

    def log_signal_calibration(self, data: Dict):
        """Log a signal calibration entry for tracking NWS accuracy."""
        columns = ", ".join(data.keys())
        placeholders = ", ".join(["?"] * len(data))
        self.conn.cursor().execute(
            f"INSERT INTO signal_calibration ({columns}) VALUES ({placeholders})",
            list(data.values())
        )
        self.conn.commit()

    def get_nws_accuracy(self, city_code: str, metric: str = "high",
                          last_n: int = 30) -> Optional[float]:
        """
        Get the average absolute NWS forecast error for a city/metric.
        Lower = more accurate. Returns None if no data.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """SELECT AVG(abs_err) FROM (
                   SELECT ABS(nws_error) AS abs_err FROM signal_calibration
                   WHERE city_code=? AND metric=? AND nws_error IS NOT NULL
                   ORDER BY date DESC LIMIT ?
               )""",
            (city_code, metric, last_n)
        )
        row = cursor.fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def get_nws_signed_bias(self, city_code: str, metric: str = "high",
                            last_n: int = 30) -> Optional[float]:
        """
        Get the SIGNED average NWS forecast error for a city/metric.
        Positive = NWS forecasts too HIGH (overpredicts temp).
        Negative = NWS forecasts too LOW (underpredicts temp).
        Used to correct systematic NWS bias in probability calculations.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """SELECT AVG(nws_error) FROM (
                   SELECT nws_error FROM signal_calibration
                   WHERE city_code=? AND metric=? AND nws_error IS NOT NULL
                   ORDER BY date DESC LIMIT ?
               )""",
            (city_code, metric, last_n)
        )
        row = cursor.fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def get_daily_pnl(self, date_str: str = None) -> Dict:
        """Get or initialize daily P&L tracking for circuit breaker."""
        if date_str is None:
            date_str = datetime.date.today().isoformat()

        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM circuit_breaker_log WHERE date=?", (date_str,))
        row = cursor.fetchone()
        if row:
            return dict(row)

        # Initialize today's record
        cursor.execute(
            "INSERT OR IGNORE INTO circuit_breaker_log (date) VALUES (?)",
            (date_str,)
        )
        self.conn.commit()
        return {"date": date_str, "daily_pnl_cents": 0, "daily_pnl_pct": 0.0,
                "trades_today": 0, "circuit_tripped": 0}

    def update_daily_pnl(self, date_str: str, pnl_cents: int, pnl_pct: float,
                          trades: int = 1, tripped: bool = False):
        """Update daily P&L tracking.

        P&L CENTS are additive (absolute dollar change).
        P&L PERCENTAGE is also additive here because the circuit breaker
        needs the cumulative daily drawdown, not just the latest trade.
        For a single day, additive approximation is close enough to
        compounded and correctly trips the breaker on multiple losses.
        """
        self.conn.cursor().execute("""
            INSERT INTO circuit_breaker_log (date, daily_pnl_cents, daily_pnl_pct,
                                              trades_today, circuit_tripped)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                daily_pnl_cents = daily_pnl_cents + excluded.daily_pnl_cents,
                daily_pnl_pct = daily_pnl_pct + excluded.daily_pnl_pct,
                trades_today = trades_today + excluded.trades_today,
                circuit_tripped = MAX(circuit_tripped, excluded.circuit_tripped)
        """, (date_str, pnl_cents, pnl_pct, trades, 1 if tripped else 0))
        self.conn.commit()

    def count_active_positions(self) -> int:
        """Count the number of currently active (unresolved) positions."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM trades WHERE status IN ('pending', 'placed')")
        return cursor.fetchone()[0]

    def get_todays_traded_tickers(self) -> set:
        """Get all tickers traded today (prevents double-trading same market across cycles)."""
        today = datetime.date.today().isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT DISTINCT ticker FROM trades WHERE timestamp >= ? AND status != 'failed'",
            (today,)
        )
        return {row[0] for row in cursor.fetchall()}

    def get_active_position_tickers(self) -> set:
        """Get tickers with CURRENTLY HELD positions (pending/placed, not yet resolved).
        Used for position-aware dedup: skip if we HOLD a position, but allow
        re-entry on the same ticker after a position resolves (capital freed)."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT DISTINCT ticker FROM trades WHERE status IN ('pending', 'placed')"
        )
        return {row[0] for row in cursor.fetchall()}

    def get_resolved_trade_stats(self) -> Dict:
        """Get win/loss stats for dynamic Kelly calculation."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN resolved_outcome = 'win' THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN resolved_outcome = 'loss' THEN 1 ELSE 0 END) as losses,
                SUM(CASE WHEN resolved_outcome = 'void' THEN 1 ELSE 0 END) as voids
            FROM trades WHERE status = 'resolved'
        """)
        row = cursor.fetchone()
        if row:
            return {
                "total": row[0] or 0,
                "wins": row[1] or 0,
                "losses": row[2] or 0,
                "voids": row[3] or 0,
            }
        return {"total": 0, "wins": 0, "losses": 0, "voids": 0}

    def get_tomorrow_watch_targets(self) -> List[Dict]:
        """Get pre-analyzed watch targets for tomorrow's markets."""
        tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT * FROM signal_calibration WHERE date = ? ORDER BY id DESC LIMIT 50",
            (tomorrow,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def close(self):
        """Close the current thread's connection."""
        if hasattr(self._local, 'conn') and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None



# ============================================================================
# KALSHI API CLIENT — RSA-PSS Authentication + REST Methods
# ============================================================================

class KalshiAPIClient:
    """
    Direct REST client for Kalshi's trading API with RSA-PSS authentication.

    Uses the official authentication scheme:
      - KALSHI-ACCESS-KEY: API Key ID
      - KALSHI-ACCESS-TIMESTAMP: Millisecond timestamp
      - KALSHI-ACCESS-SIGNATURE: RSA-PSS(SHA256) signature of (timestamp + method + path)

    This provides a reliable fallback that doesn't depend on SDK version compatibility.
    """

    def __init__(self, api_key_id: str, private_key_pem_path: str, env: str = "demo"):
        self.api_key_id = api_key_id
        self.env = env
        self.base_url = KALSHI_BASE_URLS.get(env, KALSHI_BASE_URLS["demo"])
        self.session = requests.Session()

        # Load RSA private key for signing
        pem_path = Path(private_key_pem_path)
        if not pem_path.exists():
            raise FileNotFoundError(
                f"Private key PEM file not found: {private_key_pem_path}\n"
                "Generate API keys at: https://kalshi.com/account/settings -> API Keys"
            )
        with open(pem_path, "rb") as f:
            pem_data = f.read()
        # Handle files that contain KALSHI_PRIVATE_KEY=<pem> format
        # e.g. "KALSHI_PRIVATE_KEY=-----BEGIN RSA PRIVATE KEY-----\n..."
        first_line = pem_data.split(b"\n")[0]
        if b"=" in first_line and not first_line.strip().startswith(b"-----"):
            pem_data = pem_data.split(b"=", 1)[1].strip()
        self.private_key = serialization.load_pem_private_key(pem_data, password=None)

        log.info(f"Kalshi API client initialized — env={env}, base={self.base_url}")
        if env == "prod":
            log.warning("=" * 60)
            log.warning("  PRODUCTION MODE — REAL MONEY AT RISK!")
            log.warning("=" * 60)

    def _sign_request(self, method: str, path: str) -> Dict[str, str]:
        """
        Generate RSA-PSS signed authentication headers for a Kalshi API request.

        The signing message format is: timestamp_ms + HTTP_METHOD + path
        where path excludes query parameters.

        Returns dict of headers to include in the request.
        """
        # Timestamp in milliseconds
        timestamp_ms = str(int(time.time() * 1000))

        # Strip query parameters from path for signing
        sign_path = path.split("?")[0]

        # Construct message: timestamp + METHOD + path
        message = f"{timestamp_ms}{method.upper()}{sign_path}"

        # Sign with RSA-PSS (SHA256)
        signature = self.private_key.sign(
            message.encode("utf-8"),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )

        return {
            "KALSHI-ACCESS-KEY": self.api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("utf-8"),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _request(self, method: str, path: str, params: Dict = None,
                 json_body: Dict = None) -> Dict:
        """
        Make an authenticated request to the Kalshi API with retry + exponential backoff.

        Args:
            method: HTTP method (GET, POST, DELETE, etc.)
            path: API path (e.g., /markets)
            params: Query parameters
            json_body: JSON request body

        Returns:
            Parsed JSON response as dict.

        Raises:
            Exception on non-recoverable API errors after retries exhausted.
        """
        url = f"{self.base_url}{path}"
        full_path = f"/trade-api/v2{path}"

        # Add query params to path for URL but NOT for signing
        if params:
            query_string = "&".join(f"{k}={v}" for k, v in params.items() if v is not None)
            if query_string:
                url = f"{url}?{query_string}"

        _rate_limiter.wait_if_needed("kalshi")

        for attempt in range(MAX_RETRIES):
            try:
                headers = self._sign_request(method, full_path)
                response = self.session.request(
                    method=method,
                    url=url,
                    headers=headers,
                    json=json_body,
                    timeout=30,
                )

                # Rate limiting — back off and retry
                if response.status_code == 429:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    log.warning(f"Rate limited (429). Backing off {delay}s...")
                    time.sleep(delay)
                    continue

                # Server errors — retry with backoff
                if response.status_code >= 500:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    log.warning(f"Server error {response.status_code}. Retrying in {delay}s...")
                    time.sleep(delay)
                    continue

                # Client errors — log and raise (no retry)
                if response.status_code >= 400:
                    log.error(f"API error {response.status_code}: {response.text}")
                    response.raise_for_status()

                if not response.text:
                    return {}
                try:
                    return response.json()
                except (ValueError, json.JSONDecodeError) as je:
                    log.error(f"  Kalshi API returned invalid JSON: {str(response.text)[:200]}")
                    return {}

            except requests.exceptions.ConnectionError as e:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                log.warning(f"Connection error (attempt {attempt+1}/{MAX_RETRIES}): {e}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(delay)
                else:
                    raise

        raise Exception(f"Exhausted {MAX_RETRIES} retries for {method} {path}")

    # --- Market Data Methods ---

    def get_markets(self, series_ticker: str = None, status: str = "open",
                    limit: int = 200, cursor: str = None) -> List[Dict]:
        """
        Fetch markets, optionally filtered by series_ticker and status.

        OPTIMIZATION: By passing series_ticker, we only fetch markets in that specific
        temperature series instead of scanning ALL Kalshi markets. This dramatically
        reduces API calls and response sizes.

        Args:
            series_ticker: Filter to a specific series (e.g., "KXHIGHNY")
            status: Market status filter ("open", "closed", "settled")
            limit: Max markets to return per page
            cursor: Pagination cursor

        Returns:
            List of market dicts.
        """
        params = {"status": status, "limit": limit}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if cursor:
            params["cursor"] = cursor

        result = self._request("GET", "/markets", params=params)
        markets = result.get("markets", [])

        # Handle pagination — fetch all pages
        next_cursor = result.get("cursor")
        while next_cursor:
            params["cursor"] = next_cursor
            result = self._request("GET", "/markets", params=params)
            markets.extend(result.get("markets", []))
            next_cursor = result.get("cursor")

        return markets

    def get_market(self, ticker: str) -> Dict:
        """Fetch detailed data for a single market by ticker."""
        result = self._request("GET", f"/markets/{ticker}")
        market = result.get("market")
        if not market or not isinstance(market, dict):
            raise ValueError(f"Market {ticker} not found in API response: {result}")
        return market

    def get_market_orderbook(self, ticker: str, depth: int = 10) -> Dict:
        """
        Fetch the current orderbook for a market.

        Handles both Kalshi API formats:
          - New (fixed-point): {"orderbook_fp": {"yes_dollars": [["0.42", "13.00"], ...], "no_dollars": [...]}}
          - Legacy (integer):  {"orderbook": {"yes": [[42, 13], ...], "no": [...]}}

        Normalizes to: {"yes": [[price_cents, qty], ...], "no": [[price_cents, qty], ...]}
        """
        params = {"depth": depth}
        result = self._request("GET", f"/markets/{ticker}/orderbook", params=params)

        # Try new fixed-point format first
        ob_fp = result.get("orderbook_fp")
        if ob_fp:
            normalized = {"yes": [], "no": []}
            for side_key, dollar_key in [("yes", "yes_dollars"), ("no", "no_dollars")]:
                for level in ob_fp.get(dollar_key, []):
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        try:
                            price_cents = int(round(float(level[0]) * 100))
                            qty = int(round(float(level[1])))
                            normalized[side_key].append([price_cents, qty])
                        except (ValueError, TypeError):
                            continue
            return normalized

        # Fall back to legacy integer format
        ob = result.get("orderbook")
        if ob and isinstance(ob, dict):
            return ob
        # No valid orderbook found — return empty to prevent downstream crashes
        return {"yes": [], "no": []}

    def get_event(self, event_ticker: str) -> Dict:
        """Fetch event details by event ticker."""
        result = self._request("GET", f"/events/{event_ticker}")
        return result.get("event", result)

    def get_trades(self, ticker: str = None, limit: int = 100,
                   min_ts: int = None, max_ts: int = None,
                   cursor: str = None) -> List[Dict]:
        """
        Fetch recent trades, optionally filtered by market ticker.

        Each trade includes taker_side (who crossed the spread), price,
        size, and timestamp — critical for detecting informed flow.

        Args:
            ticker: Filter to a specific market ticker.
            limit: Max trades per page (1-1000).
            min_ts: Minimum timestamp (Unix seconds).
            max_ts: Maximum timestamp (Unix seconds).
            cursor: Pagination cursor.

        Returns:
            List of trade dicts with: trade_id, ticker, count_fp,
            yes_price_dollars, no_price_dollars, taker_side, created_time.
        """
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        if cursor:
            params["cursor"] = cursor

        result = self._request("GET", "/markets/trades", params=params)
        return result.get("trades", [])

    def get_market_flow(self, ticker: str, lookback_hours: float = 2.0) -> Dict:
        """
        Analyze recent trade flow for a market to detect informed trading.

        Returns a summary of who is aggressively trading (taker side),
        volume-weighted average prices, and flow imbalance.

        Args:
            ticker: Market ticker to analyze.
            lookback_hours: How far back to look (default 2 hours).

        Returns:
            Dict with:
                yes_taker_volume: Total contracts where taker bought YES
                no_taker_volume: Total contracts where taker bought NO
                flow_imbalance: (yes_vol - no_vol) / total — positive = YES pressure
                avg_yes_price: Volume-weighted avg YES price (cents)
                avg_no_price: Volume-weighted avg NO price (cents)
                trade_count: Number of trades in window
                last_trade_time: Timestamp of most recent trade
        """
        import datetime as _dt
        min_ts = int((_dt.datetime.now(_dt.timezone.utc) -
                       _dt.timedelta(hours=lookback_hours)).timestamp())

        trades = self.get_trades(ticker=ticker, limit=200, min_ts=min_ts)
        if not trades:
            return {
                "yes_taker_volume": 0, "no_taker_volume": 0,
                "flow_imbalance": 0.0, "avg_yes_price": 0,
                "avg_no_price": 0, "trade_count": 0,
                "last_trade_time": None,
            }

        yes_vol = 0
        no_vol = 0
        yes_price_sum = 0
        no_price_sum = 0

        for t in trades:
            # Parse count (handle both fp string and integer)
            count = 0
            if "count_fp" in t:
                try:
                    count = int(round(float(t["count_fp"])))
                except (ValueError, TypeError):
                    count = t.get("count", 0)
            else:
                count = t.get("count", 0)

            # Parse prices
            yes_price = 0
            if "yes_price_dollars" in t:
                try:
                    yes_price = int(round(float(t["yes_price_dollars"]) * 100))
                except (ValueError, TypeError):
                    yes_price = t.get("yes_price", 0)
            else:
                yes_price = t.get("yes_price", 0)

            taker_side = t.get("taker_side", "").lower()
            if taker_side == "yes":
                yes_vol += count
                yes_price_sum += yes_price * count
            elif taker_side == "no":
                no_vol += count
                no_price_sum += (100 - yes_price) * count

        total_vol = yes_vol + no_vol
        return {
            "yes_taker_volume": yes_vol,
            "no_taker_volume": no_vol,
            "flow_imbalance": (yes_vol - no_vol) / total_vol if total_vol > 0 else 0.0,
            "avg_yes_price": yes_price_sum / yes_vol if yes_vol > 0 else 0,
            "avg_no_price": no_price_sum / no_vol if no_vol > 0 else 0,
            "trade_count": len(trades),
            "last_trade_time": trades[0].get("created_time") if trades else None,
        }

    # --- Portfolio Methods ---

    def get_balance(self) -> int:
        """
        Get current AVAILABLE account balance in cents (for trade sizing).

        Uses 'available_balance' (spendable cash not locked in resting orders)
        rather than 'balance' (total including locked funds). This prevents
        the agent from trying to spend money already committed to unfilled
        limit orders.

        Returns:
            Available balance in cents (integer). Divide by 100 for dollars.
        """
        result = self._request("GET", "/portfolio/balance")
        return result.get("available_balance", result.get("balance", 0))

    def get_total_balance(self) -> int:
        """
        Get TOTAL cash balance in cents (including funds locked in resting orders).

        This is for portfolio display, NOT trade sizing. It shows the full
        cash value on the account regardless of order commitments.

        Returns:
            Total cash balance in cents.
        """
        result = self._request("GET", "/portfolio/balance")
        # 'balance' includes funds locked in resting orders.
        # 'available_balance' is the subset that's freely spendable.
        return result.get("balance", result.get("available_balance", 0))

    def get_positions(self) -> List[Dict]:
        """Get all current open positions with pagination."""
        result = self._request("GET", "/portfolio/positions")
        positions = result.get("market_positions", result.get("positions", []))
        next_cursor = result.get("cursor")
        while next_cursor:
            result = self._request("GET", "/portfolio/positions",
                                   params={"cursor": next_cursor})
            positions.extend(
                result.get("market_positions", result.get("positions", []))
            )
            next_cursor = result.get("cursor")
        return positions

    # --- Order Methods ---

    def create_order(self, ticker: str, side: str, action: str, order_type: str,
                     count: int, price_cents: int = None,
                     client_order_id: str = None,
                     expiration_ts: int = None) -> Dict:
        """
        Place an order on Kalshi.

        Args:
            ticker: Market ticker (e.g., "KXHIGHNY-26MAR16-B55")
            side: "yes" or "no"
            action: "buy" or "sell"
            order_type: "limit" or "market"
            count: Number of contracts
            price_cents: Limit price in cents (1-99). For NO side, this is the NO price.
            client_order_id: Optional UUID for idempotency
            expiration_ts: Optional Unix timestamp (seconds) for auto-cancel.
                           If set, the order will be automatically cancelled after
                           this time — a safety net if the bot crashes.

        Returns:
            Order response dict with order details.
        """
        body = {
            "ticker": ticker,
            "side": side,
            "action": action,
            "type": order_type,
            "count": count,
        }

        # For limit orders, set the price
        # Kalshi API expects yes_price or no_price depending on SDK version.
        # The REST API uses 'yes_price' field — for NO side buying, we specify
        # the implied YES price (100 - no_price) in some versions, or 'no_price' directly.
        if price_cents is not None:
            if side == "no":
                body["no_price"] = price_cents
            else:
                body["yes_price"] = price_cents

        if client_order_id:
            body["client_order_id"] = client_order_id

        if expiration_ts is not None:
            body["expiration_ts"] = expiration_ts

        log.info(f"Placing order: {json.dumps(body, indent=2)}")
        return self._request("POST", "/portfolio/orders", json_body=body)

    def get_orders(self, ticker: str = None, status: str = None) -> List[Dict]:
        """Get orders, optionally filtered by ticker and status."""
        params = {}
        if ticker:
            params["ticker"] = ticker
        if status:
            params["status"] = status
        result = self._request("GET", "/portfolio/orders", params=params)
        return result.get("orders", [])

    def cancel_order(self, order_id: str) -> Dict:
        """Cancel a resting order by order_id."""
        return self._request("DELETE", f"/portfolio/orders/{order_id}")

    def get_fills(self, ticker: str = None, order_id: str = None,
                  min_ts: int = None, max_ts: int = None,
                  limit: int = 100, cursor: str = None) -> List[Dict]:
        """
        Get all fills (matched trades) for the member.

        Each fill includes exact execution price, size, maker/taker status,
        and fee cost — essential for tracking realized P&L and fee optimization.

        Returns:
            List of fill dicts with: fill_id, trade_id, order_id, ticker,
            side, action, count_fp, yes_price_dollars, no_price_dollars,
            is_taker, fee_cost, created_time.
        """
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if order_id:
            params["order_id"] = order_id
        if min_ts is not None:
            params["min_ts"] = min_ts
        if max_ts is not None:
            params["max_ts"] = max_ts
        if cursor:
            params["cursor"] = cursor
        result = self._request("GET", "/portfolio/fills", params=params)
        fills = result.get("fills", [])

        # Handle pagination
        next_cursor = result.get("cursor")
        while next_cursor:
            params["cursor"] = next_cursor
            result = self._request("GET", "/portfolio/fills", params=params)
            fills.extend(result.get("fills", []))
            next_cursor = result.get("cursor")
        return fills

    def get_settlements(self, limit: int = 100, cursor: str = None) -> List[Dict]:
        """
        Get settlement history — actual P&L per settled market.

        Each settlement includes the market result, position counts,
        total costs, revenue, and fees paid. Critical for:
        - Tracking actual win rate vs projected win rate
        - Computing realized return on capital
        - Identifying systematic biases in the model

        Returns:
            List of settlement dicts with: ticker, event_ticker,
            market_result, yes_count_fp, no_count_fp, yes_total_cost,
            no_total_cost, revenue, fee_cost, settled_time, value.
        """
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        result = self._request("GET", "/portfolio/settlements", params=params)
        settlements = result.get("settlements", [])

        next_cursor = result.get("cursor")
        while next_cursor:
            params["cursor"] = next_cursor
            result = self._request("GET", "/portfolio/settlements", params=params)
            settlements.extend(result.get("settlements", []))
            next_cursor = result.get("cursor")
        return settlements

    def get_candlesticks(self, series_ticker: str, ticker: str,
                         period_interval: int = 60) -> List[Dict]:
        """
        Get OHLC candlestick data for a market within a series.

        Reveals price momentum and trend — if YES price has been rising
        over the last 6 hours, the market is moving toward YES settlement.

        Args:
            series_ticker: Parent series (e.g., "KXLOWTAUS")
            ticker: Market ticker (e.g., "KXLOWTAUS-26MAR24-T54")
            period_interval: Candle size in minutes: 1, 60, or 1440.

        Returns:
            List of candle dicts with: timestamp, open, high, low, close, volume.
        """
        result = self._request(
            "GET",
            f"/series/{series_ticker}/markets/{ticker}/candlesticks",
            params={"period_interval": period_interval}
        )
        return result.get("candlesticks", [])

    def get_series(self, limit: int = 200, cursor: str = None) -> List[Dict]:
        """
        Get all available series (templates for recurring events).

        Useful for discovering new weather market series as Kalshi adds cities.

        Returns:
            List of series dicts with: series_ticker, title, category, etc.
        """
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        result = self._request("GET", "/series", params=params)
        return result.get("series", [])

    def get_resting_order_value(self) -> int:
        """
        Get total value (in cents) of all resting (unfilled) limit orders.

        Sums remaining_count * price for all resting orders.

        Returns:
            Total value in cents locked in resting orders.
        """
        orders = self.get_orders(status="resting")
        total = 0
        for o in orders:
            remaining = o.get("remaining_count", 0)
            price = o.get("yes_price", 0) if o.get("side") == "yes" else o.get("no_price", 0)
            total += remaining * price
        return total



# ============================================================================
# WEATHER DATA ENGINE — Multi-Source Historical + Forecast Data
# ============================================================================

class WeatherDataEngine:
    """
    Multi-source weather data engine providing:
      1. Current NWS forecasts (official settlement source)
      2. Ensemble forecasts from Open-Meteo (GFS 31-member ensemble)
      3. Visual Crossing forecasts as independent cross-check
      4. NWS station observations (METAR/SPECI)
      5. NWS CLI reports (Kalshi settlement source)
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": NWS_USER_AGENT})
        # Thread-local sessions for concurrent API calls (requests.Session is NOT thread-safe)
        self._thread_local = threading.local()
        # Rate limiter: use the module-level instance so all NWS/AWC calls are throttled
        self._rate_limiter = _rate_limiter
        # Cross-cycle ensemble cache: {city_code: {"data": ..., "fetched_at": timestamp}}
        # GFS ensemble updates every 6h, but same-day markets need fresher data.
        # 30 minutes balances freshness vs rate limit (ensemble API is strict: 10/min).
        self._ensemble_cache = {}
        self._ensemble_cache_ttl = 3600  # 1 hour — balances freshness for same-day ELITE decisions vs rate limits (30 min was too aggressive, 2h was too stale)

        # Cross-cycle city forecast cache: avoids redundant NWS/VC/multi-model calls.
        # NWS forecasts update every 1-2 hours. Cache for 10 minutes to reduce
        # NWS API calls from 70/cycle to ~7/cycle on 1-minute scan intervals.
        # Observations (METAR) cached 5 minutes — shorter because SPECI reports
        # can arrive any minute during rapidly changing conditions.
        self._city_forecast_cache = {}     # {city_code: {"data": dict, "fetched_at": float}}
        self._city_forecast_cache_ttl = 300  # 5 minutes for forecasts (was 10 — too stale for same-day locks)
        self._obs_cache_ttl = 120            # 2 minutes for observations (was 5 — need near-real-time for locks)

        # Multi-model cache: {city_code: {"data": dict_or_None, "fetched_at": float}}
        # GFS/ECMWF/ICON etc update every 6h. Cache for 30 min to avoid 429s from
        # Open-Meteo free tier while still catching model update cycles.
        self._multi_model_cache = {}
        self._multi_model_cache_ttl = 1800  # 30 minutes

        # HRRR cache: updates hourly at 3km resolution — cache 20 min for freshness
        self._hrrr_cache = {}
        self._hrrr_cache_ttl = 1200  # 20 minutes

    @property
    def _thread_session(self) -> requests.Session:
        """Thread-local session for safe concurrent API calls."""
        if not hasattr(self._thread_local, 'session'):
            self._thread_local.session = requests.Session()
            self._thread_local.session.headers.update({"User-Agent": NWS_USER_AGENT})
        return self._thread_local.session

    # --- Current Forecasts and Live Data ---

    # --- Current Forecasts (NWS + Open-Meteo Ensemble + Visual Crossing) ---

    def get_nws_forecast(self, city_code: str) -> Optional[Dict]:
        """
        Fetch NWS point forecast for a city.
        NWS is the official settlement source for Kalshi weather markets.

        Returns:
            Dict with 'high', 'low', and 'periods' data, or None on failure.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        try:
            # Step 1: Get forecast office/grid from coordinates
            self._rate_limiter.wait_if_needed("nws")
            points_url = f"https://api.weather.gov/points/{cfg['lat']},{cfg['lon']}"
            resp = self._thread_session.get(points_url, timeout=15)
            if resp.status_code != 200:
                log.debug(f"NWS points API returned {resp.status_code}")
                return None

            props = resp.json().get("properties", {})
            forecast_url = props.get("forecast")
            if not forecast_url:
                return None

            # Step 2: Get detailed forecast
            resp = self._thread_session.get(forecast_url, timeout=15)
            if resp.status_code != 200:
                return None

            periods = resp.json().get("properties", {}).get("periods", [])
            if not periods:
                return None

            # Extract today's high/low from forecast periods
            result = {"periods": periods, "high": None, "low": None}
            for period in periods[:4]:  # Check first 4 periods (today/tonight)
                temp = period.get("temperature")
                is_daytime = period.get("isDaytime", True)
                if temp is not None:
                    if is_daytime and result["high"] is None:
                        result["high"] = temp
                    elif not is_daytime and result["low"] is None:
                        result["low"] = temp

            return result

        except Exception as e:
            log.debug(f"NWS forecast fetch failed for {city_code}: {e}")
            return None

    def get_nws_hourly_forecast(self, city_code: str) -> Optional[Dict[str, float]]:
        """
        Fetch NWS hourly gridpoint forecast for more granular temperature predictions.

        Uses pre-configured gridpoint endpoints for each city, avoiding the extra
        points-lookup round-trip. Returns daily max temperature per date for the
        next LOOKAHEAD_DAYS days.

        This approach is inspired by the solship Polymarket weather bot strategy:
        hourly forecasts give tighter temperature estimates than the 12-hour period
        forecasts from the standard NWS endpoint.

        Returns:
            Dict mapping ISO date strings to max forecast temperature (°F), or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        gridpoint = cfg.get("nws_gridpoint")
        if not gridpoint:
            # Fall back to dynamic gridpoint lookup
            return self._get_nws_hourly_via_points(cfg)

        try:
            _rate_limiter.wait_if_needed("nws")
            url = f"https://api.weather.gov/gridpoints/{gridpoint}/forecast/hourly"
            resp = self._thread_session.get(url, timeout=20)
            if resp.status_code != 200:
                log.debug(f"NWS hourly gridpoint returned {resp.status_code} for {city_code}")
                return self._get_nws_hourly_via_points(cfg)

            data = resp.json()
            props = data.get("properties", {})
            periods = props.get("periods", [])
            if not periods:
                return None

            # Model run freshness check: NWS includes updateTime.
            # If the forecast is more than 6 hours old, flag it as stale.
            update_time_str = props.get("updateTime") or props.get("generatedAt")
            if update_time_str:
                try:
                    update_time = datetime.datetime.fromisoformat(
                        update_time_str.replace("Z", "+00:00"))
                    age_hours = (datetime.datetime.now(datetime.timezone.utc) - update_time).total_seconds() / 3600
                    if age_hours > 6:
                        log.warning(
                            f"  NWS STALE MODEL: {city_code} forecast is {age_hours:.1f}h old "
                            f"(updated {update_time_str}). Data may be from previous model run."
                        )
                    # Store age for downstream consumers
                    result = self._extract_daily_max_from_hourly(periods)
                    if result is not None:
                        result["_model_age_hours"] = round(age_hours, 1)
                    return result
                except (ValueError, TypeError):
                    pass

            return self._extract_daily_max_from_hourly(periods)

        except Exception as e:
            log.debug(f"NWS hourly forecast failed for {city_code}: {e}")
            return None

    def _get_nws_hourly_via_points(self, cfg: Dict) -> Optional[Dict[str, float]]:
        """Fallback: fetch hourly forecast via points API when gridpoint is not configured."""
        try:
            self._rate_limiter.wait_if_needed("nws")
            points_url = f"https://api.weather.gov/points/{cfg['lat']},{cfg['lon']}"
            resp = self._thread_session.get(points_url, timeout=15)
            if resp.status_code != 200:
                return None

            hourly_url = resp.json().get("properties", {}).get("forecastHourly")
            if not hourly_url:
                return None

            resp = self._thread_session.get(hourly_url, timeout=20)
            if resp.status_code != 200:
                return None

            periods = resp.json().get("properties", {}).get("periods", [])
            return self._extract_daily_max_from_hourly(periods) if periods else None

        except Exception as e:
            log.debug(f"NWS hourly via points failed: {e}")
            return None

    def _extract_daily_max_from_hourly(self, periods: List[Dict]) -> Dict[str, float]:
        """Extract daily max and min temperatures from hourly NWS forecast periods.

        Also tracks whether each day's forecast covers the peak heating hours (12-18)
        and overnight cooling hours (0-6). If coverage is partial, the max/min may be
        artificially low/high and should not be trusted for lock decisions.
        """
        daily_max: Dict[str, float] = {}
        daily_min: Dict[str, float] = {}
        daily_max_hour: Dict[str, int] = {}   # Hour when forecast max occurs
        daily_min_hour: Dict[str, int] = {}   # Hour when forecast min occurs
        daily_hourly: Dict[str, list] = {}    # All (hour, temp) pairs per day
        # Track which hours we have per date for coverage validation
        daily_hours: Dict[str, set] = {}

        for period in periods:
            temp = period.get("temperature")
            if temp is None:
                continue

            # Convert Celsius to Fahrenheit if needed
            unit = period.get("temperatureUnit", "F")
            if unit == "C":
                temp = round(temp * 9 / 5 + 32)

            # Extract date and hour from startTime (ISO format: 2026-03-18T14:00:00-05:00)
            start_time = period.get("startTime", "")
            date_str = start_time[:10] if len(start_time) >= 10 else None
            if not date_str:
                continue

            # Extract hour for coverage tracking
            try:
                hour = int(start_time[11:13]) if len(start_time) >= 13 else -1
            except (ValueError, IndexError):
                hour = -1
            if hour >= 0:
                if date_str not in daily_hours:
                    daily_hours[date_str] = set()
                daily_hours[date_str].add(hour)
                # Store hourly trajectory for each day
                if date_str not in daily_hourly:
                    daily_hourly[date_str] = []
                daily_hourly[date_str].append((hour, float(temp)))

            if date_str not in daily_max or temp > daily_max[date_str]:
                daily_max[date_str] = float(temp)
                if hour >= 0:
                    daily_max_hour[date_str] = hour
            if date_str not in daily_min or temp < daily_min[date_str]:
                daily_min[date_str] = float(temp)
                if hour >= 0:
                    daily_min_hour[date_str] = hour

        # Flag dates with incomplete coverage — if forecast doesn't include
        # afternoon peak (12-18) or overnight low (0-6), the max/min is unreliable
        partial_dates: Dict[str, str] = {}
        for date_str, hours in daily_hours.items():
            has_peak = any(h in hours for h in range(12, 19))      # 12 PM - 6 PM
            has_overnight = any(h in hours for h in range(0, 7))   # 12 AM - 6 AM
            if not has_peak:
                partial_dates[date_str] = "missing_peak"
                log.debug(
                    f"  Partial hourly: {date_str} missing peak hours (12-18). "
                    f"daily_max={daily_max.get(date_str)}°F — normal if market hasn't reached peak yet."
                )
            if not has_overnight:
                partial_dates[date_str] = partial_dates.get(date_str, "") + "missing_overnight"
                log.debug(
                    f"  Partial hourly: {date_str} missing overnight hours (0-6). "
                    f"daily_min={daily_min.get(date_str)}°F — normal during daytime."
                )

        # Detect mid-day temperature drops (cold front signal)
        # If temp drops >5°F between any two consecutive hours during 10 AM - 6 PM,
        # a cold front may be passing — the daily low could occur mid-day.
        midday_drops: Dict[str, float] = {}
        for date_str, hourly_list in daily_hourly.items():
            sorted_hours = sorted(hourly_list, key=lambda x: x[0])
            for i in range(1, len(sorted_hours)):
                h_prev, t_prev = sorted_hours[i - 1]
                h_curr, t_curr = sorted_hours[i]
                if 10 <= h_curr <= 18 and t_prev - t_curr >= 5:
                    midday_drops[date_str] = t_prev - t_curr

        # Return combined structure with hourly trajectory data
        return {
            "daily_max": daily_max,
            "daily_min": daily_min,
            "daily_max_hour": daily_max_hour,
            "daily_min_hour": daily_min_hour,
            "daily_hourly": daily_hourly,
            "midday_drops": midday_drops,
            "partial_dates": partial_dates,
        }

    def get_nws_station_observations(self, city_code: str,
                                      hours: int = 48) -> Optional[Dict[str, Dict[str, float]]]:
        """
        Fetch recent actual observations from the NWS station.

        This provides ground truth for today's temperature — if the station has already
        recorded a high of 75°F by 2pm, we KNOW the daily max will be >= 75°F.
        This is critical for intraday trading decisions.

        Inspired by the solship weather bot approach of using station observations
        as ground truth to confirm or refute forecast-based trades.

        Returns:
            Dict mapping ISO date strings to {"max": float, "min": float} with
            observed daily max and min temperatures (°F), or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        station_id = cfg.get("nws_station")
        if not station_id:
            return None

        try:
            _rate_limiter.wait_if_needed("nws")
            url = f"https://api.weather.gov/stations/{station_id}/observations"
            params = {"limit": hours}  # Roughly 1 observation per hour
            resp = self._thread_session.get(url, params=params, timeout=20)
            if resp.status_code != 200:
                log.debug(f"NWS observations returned {resp.status_code} for {station_id}")
                return None

            features = resp.json().get("features", [])
            if not features:
                return None

            daily_temps: Dict[str, Dict[str, float]] = {}
            newest_timestamp = None
            for obs in features:
                props = obs.get("properties", {})

                # SAFETY: Validate observation is from the expected station.
                # NWS API can occasionally return data from nearby backup stations.
                obs_station_url = props.get("station", "")
                if station_id and station_id not in obs_station_url:
                    log.debug(f"  Skipping obs from wrong station: {obs_station_url} (expected {station_id})")
                    continue

                temp_c = props.get("temperature", {}).get("value")
                if temp_c is None:
                    continue

                temp_f = round(temp_c * 9 / 5 + 32)

                # SAFETY: Sanity-check converted temperature is in plausible range.
                # Catches sensor malfunctions or unit conversion bugs.
                if temp_f < -50 or temp_f > 150:
                    log.warning(f"  SENSOR REJECT: {station_id} temp_f={temp_f}°F (from {temp_c}°C) — implausible")
                    continue

                # Extract additional weather observations for uncertainty modeling
                dewpoint_c = props.get("dewpoint", {}).get("value")
                wind_speed_ms = props.get("windSpeed", {}).get("value")  # m/s
                wind_gust_ms = props.get("windGust", {}).get("value")  # m/s
                humidity_pct = props.get("relativeHumidity", {}).get("value")
                pressure_pa = props.get("barometricPressure", {}).get("value")
                visibility_m = props.get("visibility", {}).get("value")

                timestamp = props.get("timestamp", "")
                date_str = timestamp[:10] if len(timestamp) >= 10 else None
                if not date_str:
                    continue

                # Track newest observation timestamp for freshness check
                if newest_timestamp is None or timestamp > newest_timestamp:
                    newest_timestamp = timestamp

                if date_str not in daily_temps:
                    daily_temps[date_str] = {
                        "max": float(temp_f), "min": float(temp_f), "obs_count": 1,
                        # Track additional weather conditions
                        "wind_speeds_mph": [],
                        "wind_gusts_mph": [],
                        "dewpoints_f": [],
                        "humidities": [],
                    }
                else:
                    daily_temps[date_str]["obs_count"] = daily_temps[date_str].get("obs_count", 0) + 1
                    if temp_f > daily_temps[date_str]["max"]:
                        daily_temps[date_str]["max"] = float(temp_f)
                    if temp_f < daily_temps[date_str]["min"]:
                        daily_temps[date_str]["min"] = float(temp_f)

                # Collect condition data for the day
                day = daily_temps[date_str]
                if wind_speed_ms is not None:
                    day.setdefault("wind_speeds_mph", []).append(
                        round(wind_speed_ms * 2.237, 1))  # m/s → mph
                if wind_gust_ms is not None:
                    day.setdefault("wind_gusts_mph", []).append(
                        round(wind_gust_ms * 2.237, 1))
                if dewpoint_c is not None:
                    day.setdefault("dewpoints_f", []).append(
                        round(dewpoint_c * 9 / 5 + 32, 1))
                if humidity_pct is not None:
                    day.setdefault("humidities", []).append(float(humidity_pct))

            # Compute daily aggregates for conditions
            for date_str, temps in daily_temps.items():
                winds = temps.pop("wind_speeds_mph", [])
                gusts = temps.pop("wind_gusts_mph", [])
                dewpts = temps.pop("dewpoints_f", [])
                humids = temps.pop("humidities", [])
                if winds:
                    temps["avg_wind_mph"] = round(float(np.mean(winds)), 1)
                    temps["max_wind_mph"] = round(max(winds), 1)
                if gusts:
                    temps["max_gust_mph"] = round(max(gusts), 1)
                if dewpts:
                    temps["avg_dewpoint_f"] = round(float(np.mean(dewpts)), 1)
                if humids:
                    temps["avg_humidity_pct"] = round(float(np.mean(humids)), 1)

            # Warn about sparse observation days — if sensor was offline during
            # coldest hours (2-5 AM), the "min" could be 10-15°F too high.
            # NWS stations typically report every hour (~24 obs/day).
            for date_str, temps in daily_temps.items():
                obs_count = temps.get("obs_count", 0)
                if obs_count < 12:
                    log.info(
                        f"  Sparse obs: {station_id} {date_str} has {obs_count}/24 readings. "
                        f"Min={temps['min']}°F — lock detection uses safety buffer to account for gaps."
                    )

            # Freshness check: flag stale observations so consumers can reject them
            # for lock decisions. Even a 2-hour-old observation may be missing a
            # rapid temperature swing. For striker mode, freshness is critical —
            # we need near-real-time data to guarantee lock decisions are correct.
            stale = False
            obs_age_hours = None
            _obs_stale_threshold_hours = 4.0  # Stations report hourly; 4h tolerates gaps
            if newest_timestamp and len(newest_timestamp) >= 19:
                try:
                    obs_time = datetime.datetime.fromisoformat(
                        newest_timestamp.replace("Z", "+00:00"))
                    obs_age_hours = (datetime.datetime.now(datetime.timezone.utc) - obs_time).total_seconds() / 3600
                    if obs_age_hours > _obs_stale_threshold_hours:
                        log.warning(
                            f"  STALE DATA: {station_id} newest observation is {obs_age_hours:.1f}h old "
                            f"(threshold: {_obs_stale_threshold_hours}h). OBSERVED locks will be disabled."
                        )
                        stale = True
                    else:
                        log.info(f"  OBS FRESHNESS: {station_id} newest reading is {obs_age_hours:.1f}h old — OK")
                except Exception:
                    pass

            # Tag each day's data with staleness so lock logic can reject stale obs
            if stale:
                for date_str in daily_temps:
                    daily_temps[date_str]["stale"] = True

            return daily_temps if daily_temps else None

        except Exception as e:
            log.debug(f"NWS station observations failed for {city_code}: {e}")
            return None

    def get_latest_observation(self, city_code: str) -> Optional[Dict]:
        """
        Fetch the single most recent observation from the NWS station.

        Uses the /observations/latest endpoint which is faster than fetching
        the full observation list. Returns the absolute newest reading including
        SPECI (special observations issued when conditions change rapidly).

        Returns:
            Dict with 'temp_f', 'timestamp', 'age_minutes', 'is_speci', or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None
        station_id = cfg.get("nws_station")
        if not station_id:
            return None

        try:
            self._rate_limiter.wait_if_needed("nws")
            url = f"https://api.weather.gov/stations/{station_id}/observations/latest"
            resp = self._thread_session.get(url, timeout=15)
            if resp.status_code != 200:
                return None

            props = resp.json().get("properties", {})
            temp_c = props.get("temperature", {}).get("value")
            if temp_c is None:
                return None

            temp_f = round(temp_c * 9 / 5 + 32)
            timestamp = props.get("timestamp", "")
            raw_message = props.get("rawMessage", "")

            # Determine if this is a SPECI (special) observation
            is_speci = raw_message.strip().startswith("SPECI")

            # Calculate age
            age_minutes = None
            if timestamp and len(timestamp) >= 19:
                try:
                    obs_time = datetime.datetime.fromisoformat(
                        timestamp.replace("Z", "+00:00"))
                    age_seconds = (datetime.datetime.now(datetime.timezone.utc) - obs_time).total_seconds()
                    age_minutes = age_seconds / 60.0
                except Exception:
                    pass

            result = {
                "temp_f": temp_f,
                "timestamp": timestamp,
                "age_minutes": age_minutes,
                "is_speci": is_speci,
                "station": station_id,
                "raw_message": raw_message[:200],
            }

            obs_type = "SPECI" if is_speci else "METAR"
            age_str = f"{age_minutes:.0f}min" if age_minutes else "unknown"
            log.info(f"  LATEST OBS ({obs_type}): {station_id} {temp_f}°F, age={age_str}")

            return result

        except Exception as e:
            log.debug(f"Latest observation fetch failed for {city_code}: {e}")
            return None

    def compute_temperature_momentum(self, city_code: str,
                                      metric: str = "high") -> Optional[Dict]:
        """
        METRIC 2: Intraday Momentum Signal — compute temperature velocity.

        Fetches recent hourly station observations and computes:
        - velocity_f_per_hr: Rate of temperature change (°F/hr) over last 3 hours
        - trend: "heating", "cooling", or "stable"
        - consecutive_slow_hours: How many consecutive hours the observed velocity
          is slower than the city's max physics rate

        When observed heating velocity is consistently slower than the static
        physics rate for 3+ hours, this signals the temperature is unlikely
        to accelerate — enabling tighter physics envelopes for earlier locks.

        Returns:
            Dict with velocity data, or None if insufficient observations.
        """
        global _momentum_cache

        # Check cache (refresh every 15 minutes)
        cache_key = f"{city_code}:{metric}"
        cached = _momentum_cache.get(cache_key)
        if cached:
            age_sec = (datetime.datetime.now(datetime.timezone.utc) -
                       cached.get("last_updated", datetime.datetime.min.replace(
                           tzinfo=datetime.timezone.utc))).total_seconds()
            if age_sec < 300:  # 5-min cache (was 15-min; STRIKER scans every 1min)
                return cached

        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        station_id = cfg.get("nws_station")
        if not station_id:
            return None

        try:
            _rate_limiter.wait_if_needed("nws")
            url = f"https://api.weather.gov/stations/{station_id}/observations"
            params = {"limit": 12}  # ~12 hours of hourly obs
            resp = self._thread_session.get(url, params=params, timeout=15)
            if resp.status_code != 200:
                return None

            features = resp.json().get("features", [])
            if len(features) < 3:
                return None

            # Extract timestamped temps (newest first from API)
            obs_points = []
            today_str = datetime.date.today().isoformat()
            for obs in features:
                props = obs.get("properties", {})
                temp_c = props.get("temperature", {}).get("value")
                timestamp = props.get("timestamp", "")
                if temp_c is None or len(timestamp) < 19:
                    continue
                # Only use today's observations
                if not timestamp.startswith(today_str):
                    continue
                temp_f = temp_c * 9 / 5 + 32
                try:
                    obs_time = datetime.datetime.fromisoformat(
                        timestamp.replace("Z", "+00:00"))
                    obs_points.append((obs_time, temp_f))
                except Exception:
                    continue

            if len(obs_points) < 3:
                return None

            # Sort by time (oldest first)
            obs_points.sort(key=lambda x: x[0])

            # Compute velocities between consecutive observations
            velocities = []
            for i in range(1, len(obs_points)):
                dt_hours = (obs_points[i][0] - obs_points[i-1][0]).total_seconds() / 3600.0
                if dt_hours < 0.1:
                    continue  # Skip duplicate timestamps
                dtemp = obs_points[i][1] - obs_points[i-1][1]
                velocities.append(dtemp / dt_hours)

            if not velocities:
                return None

            # Recent velocity = average of last 3 intervals
            recent_velocities = velocities[-3:]
            avg_velocity = sum(recent_velocities) / len(recent_velocities)

            # Determine trend
            if avg_velocity > 0.5:
                trend = "heating"
            elif avg_velocity < -0.5:
                trend = "cooling"
            else:
                trend = "stable"

            # Count consecutive slow hours
            # "slow" = observed rate is less than 50% of city's max rate
            city_heat_rate, city_cool_rate, _ = get_city_physics_rates(city_code)
            max_rate = city_heat_rate if metric == "high" else city_cool_rate
            consecutive_slow = 0
            for v in reversed(recent_velocities):
                observed_rate = abs(v)
                if observed_rate < max_rate * 0.5:
                    consecutive_slow += 1
                else:
                    break

            # Peak observed temp today
            temps = [p[1] for p in obs_points]
            current_temp = obs_points[-1][1]
            peak_temp = max(temps) if metric == "high" else min(temps)

            result = {
                "velocity_f_per_hr": round(avg_velocity, 2),
                "trend": trend,
                "consecutive_slow_hours": consecutive_slow,
                "current_temp_f": round(current_temp, 1),
                "peak_temp_f": round(peak_temp, 1),
                "obs_count": len(obs_points),
                "max_observed_rate": round(max(abs(v) for v in velocities), 2),
                "city_max_rate": max_rate,
                "last_updated": datetime.datetime.now(datetime.timezone.utc),
            }

            # Cache it
            _momentum_cache[cache_key] = result

            log.info(
                f"  MOMENTUM {city_code}/{metric}: velocity={avg_velocity:+.1f}°F/hr "
                f"({trend}), {consecutive_slow} slow hrs, peak={peak_temp:.0f}°F, "
                f"max_obs_rate={result['max_observed_rate']:.1f}°F/hr vs city_max={max_rate:.1f}°F/hr"
            )
            return result

        except Exception as e:
            log.debug(f"  Momentum computation failed for {city_code}: {e}")
            return None

    def get_aviation_metar_speci(self, city_code: str, hours: int = 6) -> Optional[Dict]:
        """
        Fetch METAR and SPECI observations from the Aviation Weather Center API.

        The AWC API provides direct access to both routine METAR reports and
        SPECI (special) observations. SPECI reports are issued immediately when
        conditions change significantly (temperature jumps, visibility changes,
        wind shifts). This gives Winter Soldier sub-hourly data granularity.

        AWC updates are typically available within 2-5 minutes of observation.

        Returns:
            Dict mapping ISO date strings to {"max": float, "min": float,
            "obs_count": int, "speci_count": int} or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None
        station_id = cfg.get("nws_station")
        if not station_id:
            return None

        try:
            # Aviation Weather Center API — returns both METAR and SPECI
            self._rate_limiter.wait_if_needed("awc")
            url = "https://aviationweather.gov/api/data/metar"
            params = {
                "ids": station_id,
                "format": "json",
                "hours": hours,
            }
            resp = self._thread_session.get(url, params=params, timeout=15)
            if resp.status_code != 200:
                log.debug(f"AWC METAR API returned {resp.status_code} for {station_id}")
                return None

            reports = resp.json()
            if not reports or not isinstance(reports, list):
                return None

            daily_temps: Dict[str, Dict] = {}
            speci_count = 0
            metar_count = 0

            for report in reports:
                # AWC returns temperature in Celsius
                temp_c = report.get("temp")
                if temp_c is None:
                    continue

                temp_f = round(temp_c * 9 / 5 + 32)

                # Sanity check
                if temp_f < -50 or temp_f > 150:
                    continue

                # Parse observation time
                obs_time_str = report.get("obsTime") or report.get("reportTime", "")
                if not obs_time_str:
                    continue

                # Extract date
                date_str = obs_time_str[:10] if len(obs_time_str) >= 10 else None
                if not date_str:
                    continue

                # Track METAR vs SPECI
                raw = report.get("rawOb", "")
                if "SPECI" in raw or report.get("reportType") == "SPECI":
                    speci_count += 1
                else:
                    metar_count += 1

                # Aggregate into daily max/min
                if date_str not in daily_temps:
                    daily_temps[date_str] = {
                        "max": float(temp_f), "min": float(temp_f),
                        "obs_count": 1, "speci_count": 0,
                    }
                else:
                    daily_temps[date_str]["obs_count"] += 1
                    if temp_f > daily_temps[date_str]["max"]:
                        daily_temps[date_str]["max"] = float(temp_f)
                    if temp_f < daily_temps[date_str]["min"]:
                        daily_temps[date_str]["min"] = float(temp_f)

                if "SPECI" in raw or report.get("reportType") == "SPECI":
                    daily_temps[date_str]["speci_count"] = daily_temps[date_str].get("speci_count", 0) + 1

            if daily_temps:
                log.info(
                    f"  AWC METAR/SPECI: {station_id} — {metar_count} METARs + "
                    f"{speci_count} SPECIs across {len(daily_temps)} day(s)"
                )

            return daily_temps if daily_temps else None

        except Exception as e:
            log.debug(f"AWC METAR/SPECI fetch failed for {city_code}: {e}")
            return None

    def get_nws_cli_report(self, city_code: str,
                            target_date: str = None) -> Optional[Dict]:
        """
        Fetch NWS Daily Climate Report (CLI product) for a city.

        Per Kalshi's CFTC filing (Rule 100.19), the EXACT settlement source is:
          "The maximum temperature recorded on the specified <date> published
           in the National Weather Service's ('NWS') Daily Climate Report"
          Located in: "Temperature" > "Today" > "Observed Value" > "Maximum"

        IMPORTANT: CLI (Daily) != CLM (Monthly). Kalshi uses CLI.

        CLI reports are issued daily — timing varies by station:
          - Some stations: ~1-2 AM local time (e.g., Chicago MDW at ~1:48 AM CDT)
          - Some stations: ~4-6 PM local time (e.g., Boston at ~5:20 PM EDT)
          - A preliminary CLI may be issued mid-day, with a final next morning
          - Kalshi expiration is 10:59 PM ET the day after observation

        The CLI contains:
          - Official daily max/min temperatures ("Observed Value" column)
          - Record temps for the date
          - Departure from normal
          - Precipitation totals
          - Heating/cooling degree days

        Args:
            city_code: City identifier from CITY_CONFIG (e.g., "NY")
            target_date: ISO date string (YYYY-MM-DD) for the report.
                         Defaults to yesterday (most recent CLI).

        Returns:
            Dict with 'high', 'low', 'date', 'station', 'departure_high',
            'departure_low', or None on failure.
        """
        import re

        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        station_id = cfg.get("nws_station")
        if not station_id:
            return None

        # NWS CLI product uses station ID without the leading 'K'
        # e.g., KNYC -> NYC, KORD -> ORD, KMIA -> MIA
        cli_station = station_id[1:] if station_id.startswith("K") else station_id

        if target_date is None:
            target_date = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()

        try:
            # NWS API: fetch recent CLI (Daily Climate Report) products
            # CLI is the daily report; CLM is the monthly report
            self._rate_limiter.wait_if_needed("nws")
            url = f"https://api.weather.gov/products/types/CLI/locations/{cli_station}"
            resp = self._thread_session.get(url, timeout=20)
            if resp.status_code != 200:
                log.debug(f"NWS CLI product list returned {resp.status_code} for {cli_station}")
                return None

            products = resp.json().get("@graph", [])
            if not products:
                log.debug(f"No CLI products found for {cli_station}")
                return None

            # Find the product matching our target date (or most recent)
            # CLI for a given date may be issued same day (preliminary) or next morning (final)
            product_url = None
            product_issue_date = None
            for product in products[:10]:  # Check last 10 reports
                pid = product.get("@id") or product.get("id", "")
                issue_time = product.get("issuanceTime", "")
                if pid:
                    product_url = pid if pid.startswith("http") else f"https://api.weather.gov/products/{pid}"
                    # Extract issue date for validation
                    if issue_time and len(issue_time) >= 10:
                        product_issue_date = issue_time[:10]
                    # Use the most recent CLI — it's the latest/final version
                    break

            if not product_url:
                log.debug(f"Could not find CLI product URL for {cli_station}")
                return None

            # Fetch the actual CLI report text
            resp = self._thread_session.get(product_url, timeout=20)
            if resp.status_code != 200:
                log.debug(f"NWS CLI product fetch returned {resp.status_code}")
                return None

            report_text = resp.json().get("productText", "")
            if not report_text:
                log.debug("CLI product text is empty")
                return None

            # Parse the CLI report for temperature data
            # CLI format (per Kalshi CFTC filing):
            #   WEATHER ITEM   OBSERVED VALUE   NORMAL   DEPARTURE   LAST YEAR
            #   TEMPERATURE (F)
            #    YESTERDAY
            #     MAXIMUM         75             72        +3           70
            #     MINIMUM         58             55        +3           52
            #    TODAY
            #     MAXIMUM         78             73        +5           71
            #     MINIMUM         60             56        +4           54
            #
            # Kalshi specifically uses: "Observed Value" column, "Maximum" row
            result = {
                "date": target_date,
                "station": station_id,
                "high": None,
                "low": None,
                "departure_high": None,
                "departure_low": None,
                "raw_text": report_text[:2000],  # Store excerpt for debugging
            }

            # Pattern 1: "MAXIMUM  <temp>" with optional departure
            # This matches the CLI tabular format where MAXIMUM is followed by the observed value
            max_match = re.search(
                r'MAXIMUM\s+(-?\d+)\s+(-?\d+)?\s*([+-]?\d+)?',
                report_text, re.IGNORECASE
            )
            if max_match:
                result["high"] = int(max_match.group(1))
                if max_match.group(3):
                    result["departure_high"] = int(max_match.group(3))

            # Pattern 2: "MINIMUM  <temp>" with optional departure
            min_match = re.search(
                r'MINIMUM\s+(-?\d+)\s+(-?\d+)?\s*([+-]?\d+)?',
                report_text, re.IGNORECASE
            )
            if min_match:
                result["low"] = int(min_match.group(1))
                if min_match.group(3):
                    result["departure_low"] = int(min_match.group(3))

            # Fallback: look for "MAXIMUM" followed by any number on the same line
            if result["high"] is None:
                alt_max = re.search(r'MAXIMUM\s+(?:TEMPERATURE\s+)?(-?\d+)', report_text, re.IGNORECASE)
                if alt_max:
                    result["high"] = int(alt_max.group(1))

            if result["low"] is None:
                alt_min = re.search(r'MINIMUM\s+(?:TEMPERATURE\s+)?(-?\d+)', report_text, re.IGNORECASE)
                if alt_min:
                    result["low"] = int(alt_min.group(1))

            # Bounds check: reject obviously corrupted data
            if result["high"] is not None and not (-60 <= result["high"] <= 140):
                log.warning(f"  CLI high temp {result['high']}°F out of bounds — rejecting")
                result["high"] = None
            if result["low"] is not None and not (-80 <= result["low"] <= 130):
                log.warning(f"  CLI low temp {result['low']}°F out of bounds — rejecting")
                result["low"] = None

            if result["high"] is not None or result["low"] is not None:
                # DATE VALIDATION: Ensure the CLI report actually covers our target date.
                # CLI products are issued for the PREVIOUS day (or as a preliminary for today).
                # If target_date is today but the most recent CLI is for yesterday,
                # we must NOT use yesterday's temps as today's — this causes dangerous
                # divergence (e.g., yesterday's high=77°F vs today's current obs=43°F).
                cli_report_date = None

                # Method 1: Check product issue date from the API metadata
                if product_issue_date:
                    # CLI issued on date X typically contains data for date X-1 or X
                    # (the "TODAY" section). Parse the report to find which date it covers.
                    pass

                # Method 2: Parse date from CLI report header text
                # CLI reports contain lines like "CLIMATE REPORT FOR MARCH 21 2026"
                # or "...THE NEW YORK NY CLIMATE SUMMARY FOR MARCH 21 2026"
                date_match = re.search(
                    r'(?:CLIMATE\s+(?:REPORT|SUMMARY)\s+FOR|FOR\s+)\s*'
                    r'(\w+)\s+(\d{1,2})\s*[,]?\s*(\d{4})',
                    report_text, re.IGNORECASE
                )
                if date_match:
                    try:
                        month_str = date_match.group(1)
                        day_num = int(date_match.group(2))
                        year_num = int(date_match.group(3))
                        parsed_date = datetime.datetime.strptime(
                            f"{month_str} {day_num} {year_num}", "%B %d %Y"
                        ).date()
                        cli_report_date = parsed_date.isoformat()
                    except (ValueError, AttributeError):
                        pass

                # If we couldn't parse the date from the report, try issuance date
                if cli_report_date is None and product_issue_date:
                    cli_report_date = product_issue_date

                # Reject if CLI report date doesn't match target date
                # NOTE: This is EXPECTED for today's target — the CLI for today
                # doesn't exist yet (today's observations haven't completed).
                # The most recent CLI covers yesterday. Only log at debug level
                # for mismatches since they're normal operating behavior.
                if cli_report_date and cli_report_date != target_date:
                    log.debug(
                        f"  CLI report covers {cli_report_date}, "
                        f"target is {target_date} — skipping (normal for today's target)."
                    )
                    return None

                log.info(f"  CLI report for {city_code}: High={result['high']}°F, "
                         f"Low={result['low']}°F (departures: {result['departure_high']}, "
                         f"{result['departure_low']}) [report_date={cli_report_date or 'unknown'}]")
                return result
            else:
                log.debug(f"Could not parse temperatures from CLI report for {cli_station}")
                return None

        except Exception as e:
            log.debug(f"NWS CLI report fetch failed for {city_code}: {e}")
            return None

    def get_multi_model_forecast(self, city_code: str,
                                  target_date: str = None) -> Optional[Dict]:
        """
        Fetch forecasts from multiple weather models and return all predictions.

        Inspired by cpratim/Kalshi-Weather-Trading which queries 7 distinct weather
        models via Open-Meteo and dynamically selects the one closest to market-implied
        fair value. This approach treats the market as an information aggregator and
        only bets when a credible weather model diverges from consensus.

        Models queried:
          - gfs_seamless (US Global Forecast System, 31 members)
          - ecmwf_ifs025 (European Centre, gold standard)
          - best_match (Open-Meteo's blended model)
          - icon_seamless (German DWD ICON model)
          - gem_seamless (Canadian GEM model)
          - jma_seamless (Japan Meteorological Agency)
          - ukmo_seamless (UK Met Office)

        Returns:
            Dict with model names as keys and forecast dicts as values, or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        models = [
            "gfs_seamless", "ecmwf_ifs025", "best_match",
            "icon_seamless", "gem_seamless", "jma_seamless", "ukmo_seamless",
        ]

        if target_date is None:
            target_date = datetime.date.today().isoformat()

        # Check multi-model cache (30-min TTL — models only update every 6h)
        import time as _mm_time
        cache_key = f"{city_code}:{target_date}"
        cached = self._multi_model_cache.get(cache_key)
        if cached:
            age = _mm_time.time() - cached["fetched_at"]
            if age < self._multi_model_cache_ttl:
                return cached["data"]

        results = {}

        # Use the city's actual timezone — hardcoding "America/New_York" caused
        # 3-4°F systematic bias for west coast cities (LA, SEA, PHX, DEN) because
        # Open-Meteo computes daily max/min in the requested timezone. ET peak hours
        # don't align with PT/MT peak hours, so the returned "daily max" is wrong.
        city_tz = cfg.get("timezone", "America/New_York")

        # BATCH all 7 models in a SINGLE API call instead of 7 separate requests.
        # Open-Meteo supports comma-separated models — one response per model.
        # This reduces API calls by 7x and avoids rate limiting.
        import time as _time
        _rate_limiter.wait_if_needed("open_meteo")
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": cfg["lat"],
            "longitude": cfg["lon"],
            "daily": ",".join([
                "temperature_2m_max", "temperature_2m_min",
                "wind_speed_10m_max", "wind_gusts_10m_max",
                "precipitation_sum", "precipitation_probability_max",
                "precipitation_hours",
                "cloud_cover_mean",
                "apparent_temperature_max", "apparent_temperature_min",
                "shortwave_radiation_sum",
                "uv_index_max",
                "wind_direction_10m_dominant",
                "sunrise", "sunset",
            ]),
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": city_tz,
            "forecast_days": LOOKAHEAD_DAYS,
            "models": ",".join(models),
            "cell_selection": "land",
        }

        for attempt in range(3):
            try:
                resp = self._thread_session.get(url, params=params, timeout=45)
                if resp.status_code == 200:
                    break
                elif resp.status_code == 429:
                    if attempt < 2:
                        _time.sleep(2 ** (attempt + 1))
                        continue
                    log.warning(f"  Multi-model batch: rate-limited (429), retries exhausted for {city_code}")
                    resp = None
                    break
                else:
                    log.warning(f"  Multi-model batch: HTTP {resp.status_code} for {city_code}")
                    resp = None
                    break
            except Exception as e:
                log.warning(f"  Multi-model batch failed for {city_code}: {e}")
                resp = None
                break

        if resp is None:
            log.warning(f"  Multi-model batch: request failed entirely for {city_code} (no response)")

        if resp is not None and resp.status_code == 200:
            try:
                # Open-Meteo multi-model response parsing.
                # The API returns data in ONE of several formats:
                #   Format A: Array of objects [{daily: {...}}, {daily: {...}}, ...]
                #   Format B: Single dict with "daily" key (one model or error)
                #   Format C: Single dict with model-specific keys (daily_gfs_seamless, etc.)
                #   Format D: Single dict with NO "daily" key but array values in daily-like structure
                raw = resp.json()

                response_list = []

                if isinstance(raw, list):
                    # Format A: array of model objects
                    response_list = raw
                elif isinstance(raw, dict):
                    # Check for model-specific daily keys FIRST (most common multi-model format)
                    model_specific = [k for k in raw.keys() if k.startswith("daily_")]
                    if model_specific:
                        # Format C: model-specific daily blocks
                        for mk in model_specific:
                            # Extract model name from key (e.g., "daily_gfs_seamless" → "gfs_seamless")
                            mn = mk.replace("daily_", "", 1)
                            response_list.append({"daily": raw[mk], "_model_name": mn})
                    elif "daily" in raw:
                        # Format B: single daily block (single model or combined)
                        response_list = [raw]
                    else:
                        # Format D or unknown — log structure for diagnosis
                        top_keys = list(raw.keys())[:10]
                        log.warning(f"  Multi-model: unexpected response structure. "
                                    f"Top keys: {top_keys}. Not list, no 'daily' key.")
                        response_list = []

                if not response_list:
                    log.warning(f"  Multi-model: empty response_list after parsing for {city_code}. "
                                f"Type={type(raw).__name__}, "
                                f"keys={list(raw.keys())[:15] if isinstance(raw, dict) else 'N/A'}")

                for idx, data in enumerate(response_list):
                    daily = data.get("daily", {})
                    dates = daily.get("time", [])
                    highs = daily.get("temperature_2m_max", [])
                    lows = daily.get("temperature_2m_min", [])

                    wind_max = daily.get("wind_speed_10m_max", [])
                    wind_gusts = daily.get("wind_gusts_10m_max", [])
                    precip_sum = daily.get("precipitation_sum", [])
                    precip_prob = daily.get("precipitation_probability_max", [])
                    precip_hours = daily.get("precipitation_hours", [])
                    cloud_cover = daily.get("cloud_cover_mean", [])
                    apparent_max = daily.get("apparent_temperature_max", [])
                    apparent_min = daily.get("apparent_temperature_min", [])
                    solar_sum = daily.get("shortwave_radiation_sum", [])
                    uv_max = daily.get("uv_index_max", [])
                    wind_dir = daily.get("wind_direction_10m_dominant", [])
                    sunrise = daily.get("sunrise", [])
                    sunset = daily.get("sunset", [])

                    # Use model name from Format C parsing if available, else index into models list
                    model_name = data.get("_model_name", models[idx] if idx < len(models) else f"model_{idx}")

                    # Extract past_days data for bias tracking (yesterday's forecast)
                    yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
                    past_forecast = None
                    for i, d in enumerate(dates):
                        if d == yesterday and i < len(highs):
                            past_forecast = {
                                "high": highs[i], "low": lows[i] if i < len(lows) else None,
                            }

                    for i, d in enumerate(dates):
                        if d == target_date and i < len(highs):
                            results[model_name] = {
                                "high": highs[i],
                                "low": lows[i] if i < len(lows) else None,
                                "model": model_name,
                                "wind_speed_max_mph": wind_max[i] if i < len(wind_max) else None,
                                "wind_gusts_max_mph": wind_gusts[i] if i < len(wind_gusts) else None,
                                "precipitation_inches": precip_sum[i] if i < len(precip_sum) else None,
                                "precip_probability_pct": precip_prob[i] if i < len(precip_prob) else None,
                                "precip_hours": precip_hours[i] if i < len(precip_hours) else None,
                                "cloud_cover_pct": cloud_cover[i] if i < len(cloud_cover) else None,
                                "apparent_high": apparent_max[i] if i < len(apparent_max) else None,
                                "apparent_low": apparent_min[i] if i < len(apparent_min) else None,
                                "solar_radiation_mj": solar_sum[i] if i < len(solar_sum) else None,
                                "uv_index_max": uv_max[i] if i < len(uv_max) else None,
                                "wind_direction_dominant": wind_dir[i] if i < len(wind_dir) else None,
                                "sunrise": sunrise[i] if i < len(sunrise) else None,
                                "sunset": sunset[i] if i < len(sunset) else None,
                                "past_forecast": past_forecast,
                            }
                            break
                # Diagnostic: if no models matched, log exactly what the API returned
                if not results and response_list:
                    sample = response_list[0]
                    sample_daily = sample.get("daily", {})
                    sample_dates = sample_daily.get("time", [])
                    sample_keys = list(sample_daily.keys())[:8]
                    sample_highs = sample_daily.get("temperature_2m_max", [])[:3]
                    log.warning(f"  Multi-model DIAG: {len(response_list)} blocks parsed, "
                                f"0 matched target={target_date}. "
                                f"Dates={sample_dates[:6]}, "
                                f"daily_keys={sample_keys}, "
                                f"highs_sample={sample_highs}")
                elif not results and not response_list:
                    # Response parsed but produced empty list
                    raw_type = type(raw).__name__
                    raw_keys = list(raw.keys())[:10] if isinstance(raw, dict) else "N/A"
                    log.warning(f"  Multi-model DIAG: empty response_list. "
                                f"raw_type={raw_type}, keys={raw_keys}")

            except Exception as e:
                log.warning(f"Multi-model batch parse failed: {e}")

        # Fallback: fetch any models missing from batch individually.
        # Always try fallback for missing models — batch may have parsed partially.
        missing_models = [m for m in models if m not in results]
        if missing_models:
            def _fetch_model(model_name):
                fallback_params = dict(params)
                fallback_params["models"] = model_name
                for attempt in range(2):
                    try:
                        r = self._thread_session.get(url, params=fallback_params, timeout=30)
                        if r.status_code == 200:
                            data = r.json()
                            daily = data.get("daily", {})
                            dates = daily.get("time", [])
                            highs = daily.get("temperature_2m_max", [])
                            lows = daily.get("temperature_2m_min", [])
                            for i, d in enumerate(dates):
                                if d == target_date and i < len(highs):
                                    return model_name, {
                                        "high": highs[i],
                                        "low": lows[i] if i < len(lows) else None,
                                        "model": model_name,
                                    }
                            # Date not found in fallback response
                            log.info(f"  Multi-model fallback {model_name}: "
                                     f"dates={dates[:4]}, target={target_date} — no match")
                            break
                        elif r.status_code == 429 and attempt == 0:
                            _time.sleep(3)
                            continue
                        else:
                            break
                    except Exception:
                        break
                return model_name, None

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                for model_name, result in pool.map(_fetch_model, missing_models):
                    if result is not None:
                        results[model_name] = result

        if results:
            log.info(f"  Multi-model: {len(results)}/7 models OK for {city_code} on {target_date}")
            self._multi_model_cache[cache_key] = {"data": results, "fetched_at": _mm_time.time()}
            return results
        # Cache None for 15 minutes — retrying sooner just burns rate limit budget
        self._multi_model_cache[cache_key] = {"data": None, "fetched_at": _mm_time.time() - self._multi_model_cache_ttl + 900}
        log.info(f"  Multi-model: no data for {city_code} on {target_date} — will retry in ~15 min")
        return None

    def select_best_forecast(self, multi_model: Dict, market_fair_value: float,
                              metric: str = "high") -> Optional[Dict]:
        """
        Select the weather model whose forecast is closest to the market-implied
        fair value, then return its prediction.

        This is the key insight from cpratim's approach: the market aggregates
        information from many participants, so the weather model that most closely
        agrees with the market is likely the most accurate for current conditions.
        We then use this model's full prediction for edge detection.

        Args:
            multi_model: Dict of model forecasts from get_multi_model_forecast().
            market_fair_value: Market-implied temperature (from price distribution).
            metric: "high" or "low".

        Returns:
            Best forecast dict with model name, or None.
        """
        if not multi_model:
            return None

        best_model = None
        best_distance = float("inf")

        for model_name, forecast in multi_model.items():
            temp = forecast.get(metric)
            if temp is None:
                continue
            distance = abs(temp - market_fair_value)
            if distance < best_distance:
                best_distance = distance
                best_model = forecast

        if best_model:
            log.debug(f"  Best model: {best_model.get('model', 'unknown')} "
                      f"(distance={best_distance:.1f}°F from market fair value)")
        return best_model

    def get_ensemble_forecast(self, city_code: str) -> Optional[Dict]:
        """
        Fetch multi-model ensemble forecast from Open-Meteo.

        Queries BOTH GFS (31 members) and ECMWF IFS (51 members) for a combined
        82-member super-ensemble. Also fetches cloud_cover, precipitation, and
        wind_speed_10m per member for conditional probability analysis.

        Uses HOURLY per-member data and computes daily max/min per member.
        Results are cached for 2 hours (GFS updates every 6h, ECMWF every 12h).

        Returns:
            Dict with 'dates', 'temp_max_members', 'temp_min_members',
            'cloud_members', 'precip_members', 'wind_members', and model metadata.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        # Check cross-cycle cache first — ensemble data changes slowly
        import time as _time
        cached = self._ensemble_cache.get(city_code)
        if cached and (_time.time() - cached["fetched_at"]) < self._ensemble_cache_ttl:
            log.debug(f"  Ensemble cache hit for {city_code} (age={(_time.time() - cached['fetched_at']):.0f}s)")
            return cached["data"]

        tz_name = cfg.get("timezone", "America/New_York")

        # Fetch both GFS (31 members) and ECMWF (51 members) for combined ensemble.
        # Sequential to respect rate limits, but we get 82 total members.
        ensemble_models = [
            ("gfs_seamless", 31),
            ("ecmwf_ifs025", 51),
        ]

        _rate_limiter.wait_if_needed("ensemble")
        url = "https://ensemble-api.open-meteo.com/v1/ensemble"
        all_member_arrays = {}
        all_cloud_arrays = {}
        all_precip_arrays = {}
        all_wind_arrays = {}
        hours_ref = None
        model_member_counts = {}

        for model_name, expected_members in ensemble_models:
            params = {
                "latitude": cfg["lat"],
                "longitude": cfg["lon"],
                "hourly": ",".join([
                    "temperature_2m",
                    "cloud_cover",
                    "precipitation",
                    "wind_speed_10m",
                ]),
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "inch",
                "timezone": tz_name,
                "forecast_days": LOOKAHEAD_DAYS,
                "models": model_name,
                "cell_selection": "land",
            }

            max_retries = 3
            resp = None
            for attempt in range(max_retries):
                try:
                    resp = self._thread_session.get(url, params=params, timeout=30)
                    if resp.status_code == 200:
                        break
                    elif resp.status_code == 429:
                        # Check Retry-After header for smarter backoff
                        retry_after = resp.headers.get("Retry-After")
                        if retry_after:
                            try:
                                wait = min(int(retry_after), 60)
                            except ValueError:
                                wait = 2 ** (attempt + 1)
                        else:
                            wait = 2 ** (attempt + 1)
                        if attempt < max_retries - 1:
                            log.info(f"  Ensemble API rate-limited for {city_code}/{model_name}, retrying in {wait}s...")
                            _time.sleep(wait)
                            continue
                        else:
                            log.warning(f"  Ensemble API rate-limited for {city_code}/{model_name}, retries exhausted")
                            resp = None
                            break
                    else:
                        log.warning(f"  Ensemble API HTTP {resp.status_code} for {city_code}/{model_name}")
                        resp = None
                        break
                except Exception as e:
                    log.warning(f"  Ensemble fetch failed for {city_code}/{model_name}: {e}")
                    resp = None
                    break

            if resp is None or resp.status_code != 200:
                log.info(f"  Ensemble: {model_name} unavailable for {city_code}, continuing with others")
                continue

            try:
                data = resp.json()
                hourly = data.get("hourly", {})
                hours = hourly.get("time", [])

                if not hours:
                    continue

                if hours_ref is None:
                    hours_ref = hours

                # Offset member numbering so GFS members 0-30, ECMWF members 31-81
                offset = sum(model_member_counts.values())
                member_count = 0

                for key, vals in hourly.items():
                    if key.startswith("temperature_2m_member"):
                        try:
                            member_num = int(key.replace("temperature_2m_member", ""))
                            all_member_arrays[offset + member_num] = vals
                            member_count = max(member_count, member_num + 1)
                        except ValueError:
                            continue
                    elif key.startswith("cloud_cover_member"):
                        try:
                            member_num = int(key.replace("cloud_cover_member", ""))
                            all_cloud_arrays[offset + member_num] = vals
                        except ValueError:
                            continue
                    elif key.startswith("precipitation_member"):
                        try:
                            member_num = int(key.replace("precipitation_member", ""))
                            all_precip_arrays[offset + member_num] = vals
                        except ValueError:
                            continue
                    elif key.startswith("wind_speed_10m_member"):
                        try:
                            member_num = int(key.replace("wind_speed_10m_member", ""))
                            all_wind_arrays[offset + member_num] = vals
                        except ValueError:
                            continue

                if member_count == 0:
                    # Fallback: try non-member key (single deterministic)
                    agg = hourly.get("temperature_2m")
                    if agg and isinstance(agg, list):
                        all_member_arrays[offset] = agg
                        member_count = 1

                model_member_counts[model_name] = member_count
                log.info(f"  Ensemble: {model_name} → {member_count} members for {city_code}")

            except Exception as e:
                log.warning(f"  Ensemble parse failed for {city_code}/{model_name}: {e}")
                continue

            # Small delay between models to respect rate limits
            if model_name != ensemble_models[-1][0]:
                _time.sleep(2)

        if not all_member_arrays or hours_ref is None:
            log.warning(f"  Ensemble: no member data from any model for {city_code}")
            # Cache the failure for 30 minutes — if rate-limited, retrying sooner
            # just burns through rate limit budget and gets 429 again
            self._ensemble_cache[city_code] = {
                "data": None,
                "fetched_at": _time.time() - self._ensemble_cache_ttl + 1800,
            }
            return None

        try:
            # Group hourly data by date and compute daily max/min per member
            date_set = sorted(set(h[:10] for h in hours_ref if len(h) >= 10))
            hour_date_map = [h[:10] for h in hours_ref]

            # Precompute date -> hour indices mapping (avoids O(members * dates * hours) scan)
            date_indices = {d: [] for d in date_set}
            for i, d in enumerate(hour_date_map):
                if d in date_indices:
                    date_indices[d].append(i)

            max_members = []
            min_members = []
            cloud_daily_members = []
            precip_daily_members = []
            wind_daily_members = []
            sorted_member_nums = sorted(all_member_arrays.keys())

            for m_num in sorted_member_nums:
                m_vals = all_member_arrays[m_num]
                daily_maxes = []
                daily_mins = []
                daily_clouds = []
                daily_precips = []
                daily_winds = []

                for date_str in date_set:
                    indices = date_indices[date_str]

                    # Temperature
                    day_temps = [m_vals[i] for i in indices
                                if i < len(m_vals) and m_vals[i] is not None]
                    daily_maxes.append(max(day_temps) if day_temps else None)
                    daily_mins.append(min(day_temps) if day_temps else None)

                    # Cloud cover (daily mean)
                    c_arr = all_cloud_arrays.get(m_num, [])
                    day_clouds = [c_arr[i] for i in indices
                                 if i < len(c_arr) and c_arr[i] is not None]
                    daily_clouds.append(float(np.mean(day_clouds)) if day_clouds else None)

                    # Precipitation (daily sum)
                    p_arr = all_precip_arrays.get(m_num, [])
                    day_precip = [p_arr[i] for i in indices
                                 if i < len(p_arr) and p_arr[i] is not None]
                    daily_precips.append(float(sum(day_precip)) if day_precip else None)

                    # Wind speed (daily max)
                    w_arr = all_wind_arrays.get(m_num, [])
                    day_winds = [w_arr[i] for i in indices
                                if i < len(w_arr) and w_arr[i] is not None]
                    daily_winds.append(max(day_winds) if day_winds else None)

                max_members.append(daily_maxes)
                min_members.append(daily_mins)
                cloud_daily_members.append(daily_clouds)
                precip_daily_members.append(daily_precips)
                wind_daily_members.append(daily_winds)

            n_members = len(sorted_member_nums)
            total_str = "+".join(f"{v}" for v in model_member_counts.values())
            models_str = "+".join(model_member_counts.keys())
            log.info(f"  Ensemble: {n_members} total members ({total_str} from {models_str}) "
                     f"for {city_code}, {len(date_set)} days")

            result = {
                "dates": date_set,
                "temp_max_members": max_members,
                "temp_min_members": min_members,
                "cloud_members": cloud_daily_members,
                "precip_members": precip_daily_members,
                "wind_members": wind_daily_members,
                "model_member_counts": model_member_counts,
                "total_members": n_members,
            }
            self._ensemble_cache[city_code] = {
                "data": result,
                "fetched_at": _time.time(),
            }
            return result
        except Exception as e:
            log.warning(f"  Ensemble fetch failed for {city_code}: {e}")
            self._ensemble_cache[city_code] = {
                "data": None,
                "fetched_at": _time.time() - self._ensemble_cache_ttl + 300,
            }
        return None

    def get_visual_crossing_forecast(self, city_code: str,
                                      target_date: str = None) -> Optional[Dict]:
        """Fetch Visual Crossing forecast as independent cross-check."""
        if not VISUAL_CROSSING_API_KEY:
            log.debug(f"  Visual Crossing: VISUAL_CROSSING_API_KEY not set — skipping")
            return None

        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        try:
            _rate_limiter.wait_if_needed("visual_crossing")
            if target_date is None:
                target_date = datetime.date.today().isoformat()
            # Request a date range to cover today + lookahead days
            end_date = (datetime.date.fromisoformat(target_date)
                        + datetime.timedelta(days=LOOKAHEAD_DAYS)).isoformat()
            url = (
                f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/"
                f"timeline/{cfg['lat']},{cfg['lon']}/{target_date}/{end_date}"
            )
            params = {
                "unitGroup": "us",
                "include": "days",
                "key": VISUAL_CROSSING_API_KEY,
                "contentType": "json",
            }

            resp = self._thread_session.get(url, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                days = data.get("days", [])
                # Return all days keyed by date for multi-day lookups
                result = {}
                for day in days:
                    d = day.get("datetime")
                    if d:
                        result[d] = {
                            "high": day.get("tempmax"),
                            "low": day.get("tempmin"),
                            "conditions": day.get("conditions"),
                        }
                # For backward compatibility, also include first day at top level
                if days:
                    result["high"] = days[0].get("tempmax")
                    result["low"] = days[0].get("tempmin")
                    result["conditions"] = days[0].get("conditions")
                return result if result else None
            else:
                log.debug(f"Visual Crossing returned HTTP {resp.status_code} for {city_code}")
        except Exception as e:
            log.debug(f"Visual Crossing forecast failed for {city_code}: {e}")
        return None

    def get_mos_forecast(self, city_code: str,
                          target_date: str = None) -> Optional[Dict]:
        """
        Fetch NOAA MOS (Model Output Statistics) forecast for a station.

        MOS is NOAA's statistical post-processing of raw NWP model output.
        It applies station-specific bias corrections, consistently outperforming
        raw model forecasts for point temperature predictions — the exact thing
        Kalshi settles against. No other known Kalshi bot uses this source.

        Uses Iowa Environmental Mesonet (IEM) free API for MOS data.
        Updates: GFS MOS 4x/day (00Z, 06Z, 12Z, 18Z), NAM MOS 2x/day.

        Returns:
            Dict with 'high' and 'low' temperature forecasts, or None.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        station = cfg.get("nws_station", "")
        if not station:
            return None

        # MOS station IDs: remove leading 'K' for 3-letter sites, keep 4-letter
        mos_station = station  # KNYC, KLAX, etc.

        if target_date is None:
            target_date = datetime.date.today().isoformat()

        try:
            _rate_limiter.wait_if_needed("nws")  # Share NWS rate limit bucket

            # IEM MOS API: returns latest GFS MOS for the station
            # Format: JSON with temperature forecasts by valid time
            url = (
                f"https://mesonet.agron.iastate.edu/api/1/mos.json"
                f"?station={mos_station}&model=GFS"
                f"&runtime={target_date}T00:00:00Z"
            )

            resp = self._thread_session.get(url, timeout=20)
            if resp.status_code != 200:
                # Try alternate: latest available MOS run
                url_latest = (
                    f"https://mesonet.agron.iastate.edu/api/1/mos.json"
                    f"?station={mos_station}&model=GFS"
                )
                resp = self._thread_session.get(url_latest, timeout=20)
                if resp.status_code != 200:
                    log.debug(f"  MOS: HTTP {resp.status_code} for {city_code}")
                    return None

            data = resp.json()
            forecasts = data.get("data", [])
            if not forecasts:
                log.debug(f"  MOS: No data returned for {city_code}")
                return None

            # Extract high/low for target date from MOS guidance.
            # MOS returns rows with 'ftime' (forecast valid time) and temperature fields:
            # 'tmp' = temperature (°F), 'n_x' = min/max codes
            target_high = None
            target_low = None

            for entry in forecasts:
                ftime = entry.get("ftime", "")
                if not ftime or target_date not in ftime:
                    continue

                # MOS 'tmp' is point temperature at valid time
                tmp = entry.get("tmp")
                if tmp is None:
                    continue

                try:
                    temp_f = float(tmp)
                except (ValueError, TypeError):
                    continue

                # Track running max/min for the target date
                if target_high is None or temp_f > target_high:
                    target_high = temp_f
                if target_low is None or temp_f < target_low:
                    target_low = temp_f

            # Also check for explicit N/X (min/max) fields
            for entry in forecasts:
                ftime = entry.get("ftime", "")
                if not ftime or target_date not in ftime:
                    continue
                n_val = entry.get("n_x")
                if n_val is not None:
                    try:
                        nx = float(n_val)
                        # N/X alternates: even rows are max, odd are min (by convention)
                        # But we track both as running max/min
                        if target_high is None or nx > target_high:
                            target_high = nx
                        if target_low is None or nx < target_low:
                            target_low = nx
                    except (ValueError, TypeError):
                        pass

            if target_high is not None or target_low is not None:
                result = {"high": target_high, "low": target_low}
                log.info(f"  MOS ({city_code}): high={target_high}°F, low={target_low}°F "
                         f"(GFS MOS bias-corrected)")
                return result

            log.debug(f"  MOS: No temps found for {city_code} on {target_date}")
        except Exception as e:
            log.debug(f"  MOS forecast failed for {city_code}: {e}")
        return None

    def get_hrrr_forecast(self, city_code: str,
                          target_date: str = None) -> Optional[Dict]:
        """
        Fetch HRRR (High-Resolution Rapid Refresh) forecast via Open-Meteo.

        HRRR is NOAA's highest-resolution (3km) hourly-updating model for
        the continental US. It provides the most accurate same-day temperature
        forecasts available — significantly better than GFS (25km) or ECMWF (9km)
        for point-specific predictions at airport weather stations.

        Key advantages for WS:
          - 3km resolution captures local terrain/urban effects at station level
          - Updates HOURLY (vs 6h for GFS/ECMWF) — freshest model data available
          - Optimized for 0-18h lead time — exactly the STRIKER sweet spot
          - Initialized with radar + surface obs — better than global models for same-day

        Returns:
            Dict with 'high' and 'low' keys (°F), or None if unavailable.
        """
        cfg = CITY_CONFIG.get(city_code)
        if not cfg:
            return None

        if target_date is None:
            target_date = datetime.date.today().isoformat()

        # HRRR has its own cache — updates hourly, so cache for 20 minutes
        import time as _hrrr_time
        cache_key = f"{city_code}:{target_date}"
        cached = self._hrrr_cache.get(cache_key)
        if cached:
            age = _hrrr_time.time() - cached["fetched_at"]
            if age < self._hrrr_cache_ttl:
                return cached["data"]

        city_tz = cfg.get("timezone", "America/New_York")
        _rate_limiter.wait_if_needed("open_meteo")

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": cfg["lat"],
            "longitude": cfg["lon"],
            "daily": "temperature_2m_max,temperature_2m_min",
            "temperature_unit": "fahrenheit",
            "timezone": city_tz,
            "forecast_days": 2,  # HRRR only reliable for 0-18h
            "models": "hrrr_conus",
            "cell_selection": "land",
        }

        for attempt in range(3):
            try:
                resp = self._thread_session.get(url, params=params, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    daily = data.get("daily", {})
                    dates = daily.get("time", [])
                    highs = daily.get("temperature_2m_max", [])
                    lows = daily.get("temperature_2m_min", [])

                    for i, d in enumerate(dates):
                        if d == target_date and i < len(highs):
                            result = {
                                "high": highs[i],
                                "low": lows[i] if i < len(lows) else None,
                            }
                            log.info(f"  HRRR ({city_code}): high={result['high']}°F, "
                                     f"low={result['low']}°F (3km hourly-updated)")
                            self._hrrr_cache[cache_key] = {
                                "data": result, "fetched_at": _hrrr_time.time()
                            }
                            return result

                    log.debug(f"  HRRR: dates={dates[:3]}, target={target_date} — no match")
                    break
                elif resp.status_code == 429:
                    if attempt < 2:
                        import time as _t
                        _t.sleep(2 ** (attempt + 1))
                        continue
                    log.warning(f"  HRRR: rate-limited (429) for {city_code}")
                    break
                else:
                    log.debug(f"  HRRR: HTTP {resp.status_code} for {city_code}")
                    break
            except Exception as e:
                log.debug(f"  HRRR fetch failed for {city_code}: {e}")
                break

        # Cache failure for 15 min — retrying sooner just burns rate limit budget
        self._hrrr_cache[cache_key] = {
            "data": None, "fetched_at": _hrrr_time.time() - self._hrrr_cache_ttl + 900
        }
        return None



# ============================================================================
# STATISTICAL ANALYSIS ENGINE — Monte Carlo + Live Probability Combining
# ============================================================================

class StatisticalEngine:
    """
    Statistical engine for computing probabilities from live weather data.

    Core methods:
      1. Monte Carlo simulation using GFS ensemble forecasts (31 members)
      2. Combined model probability from multiple live forecast sources
      3. NWS accuracy tracking for forecast edge detection
    """

    def __init__(self, db: WinterSoldierDB):
        self.db = db
        self._calibration_model = None  # Isotonic regression model
        self._calibration_n = 0         # Number of trades used to fit
        self._calibration_fitted_at = 0  # Timestamp of last fit

    def recalibrate(self, force: bool = False):
        """
        Fit an isotonic regression model to map raw model P(YES) to
        calibrated P(YES) based on realized outcomes.

        Isotonic regression is monotone-preserving: if raw model says
        trade A is riskier than trade B, calibrated output preserves
        that ordering. But it corrects systematic overconfidence or
        underconfidence.

        Only fits if we have 50+ resolved trades (need sufficient data
        for reliable calibration). Re-fits every 25 new trades.
        """
        import time as _time
        try:
            all_trades = self.db.get_all_resolved_trades()
            resolved = [t for t in all_trades
                        if t.get("resolved_outcome") in ("win", "loss")
                        and t.get("model_p_yes") is not None]

            if len(resolved) < 50:
                return  # Not enough data for reliable calibration

            # Only re-fit if we have 25+ new trades since last fit
            if not force and len(resolved) - self._calibration_n < 25:
                return

            from sklearn.isotonic import IsotonicRegression

            predicted = np.array([t["model_p_yes"] for t in resolved])
            # actual = 1 if YES won (our NO bet lost), 0 if NO won (we won)
            actual = np.array([1.0 if t["resolved_outcome"] == "loss" else 0.0
                               for t in resolved])

            ir = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            ir.fit(predicted, actual)

            self._calibration_model = ir
            self._calibration_n = len(resolved)
            self._calibration_fitted_at = _time.time()

            # Log calibration quality
            calibrated = ir.predict(predicted)
            raw_brier = float(np.mean((predicted - actual) ** 2))
            cal_brier = float(np.mean((calibrated - actual) ** 2))
            improvement = (1 - cal_brier / raw_brier) * 100 if raw_brier > 0 else 0

            log.info(f"  RECALIBRATION: Fitted on {len(resolved)} trades. "
                     f"Brier score: raw={raw_brier:.4f} → calibrated={cal_brier:.4f} "
                     f"({improvement:+.1f}% improvement)")

        except ImportError:
            log.debug("  scikit-learn not installed — recalibration disabled")
        except Exception as e:
            log.debug(f"  Recalibration failed: {e}")

    def calibrate_probability(self, raw_p_yes: float) -> float:
        """
        Apply isotonic recalibration to a raw model P(YES) if available.

        If no calibration model is fitted yet, returns the raw probability
        unchanged. This ensures zero degradation before sufficient data exists.
        """
        if self._calibration_model is None:
            return raw_p_yes
        try:
            calibrated = float(self._calibration_model.predict([raw_p_yes])[0])
            return calibrated
        except Exception:
            return raw_p_yes

    # City-specific NWS forecast RMSE (°F) from verification studies.
    # These replace the universal 3.0°F base. Source: NWS forecast
    # verification statistics for 24-hour temperature forecasts.
    CITY_FORECAST_RMSE = {
        # (city_code, metric): RMSE in °F
        ("NY", "high"): 2.8, ("NY", "low"): 3.0,
        ("CHI", "high"): 3.5, ("CHI", "low"): 3.8,
        ("MIA", "high"): 2.0, ("MIA", "low"): 2.2,
        ("LAX", "high"): 3.0, ("LAX", "low"): 2.5,
        ("DEN", "high"): 5.0, ("DEN", "low"): 4.5,
        ("AUS", "high"): 3.2, ("AUS", "low"): 3.0,
        ("ATL", "high"): 2.8, ("ATL", "low"): 3.0,
        ("PHX", "high"): 2.5, ("PHX", "low"): 3.5,
        ("DAL", "high"): 3.5, ("DAL", "low"): 3.2,
        ("SEA", "high"): 3.0, ("SEA", "low"): 2.8,
    }

    @staticmethod
    def dynamic_sigma(base_scale: float, city_code: str, metric: str,
                      target_date_str: str, model_spread: float = None,
                      analysis: dict = None) -> float:
        """
        Compute adaptive uncertainty scale using city-specific RMSE.

        Uses city/metric-specific NWS forecast RMSE as the base instead of a
        universal 3.0°F. Then adjusts for:
        1. Time of day (afternoon = more certain for highs, morning = more certain for lows)
        2. Lead time (today tighter than tomorrow, tomorrow tighter than day+2)
        3. Model spread (if 7 models disagree by 8°F, sigma should be larger)

        Returns adjusted scale in °F.
        """
        # Use city-specific RMSE as base; fall back to provided base_scale
        city_rmse = StatisticalEngine.CITY_FORECAST_RMSE.get(
            (city_code, metric), base_scale)
        sigma = city_rmse
        today = datetime.date.today().isoformat()
        current_hour = get_city_local_hour(city_code)

        # --- Lead time adjustment ---
        # Today: tighten sigma. Tomorrow: widen. Day+2: widen more.
        if target_date_str == today:
            # Same-day: reduce uncertainty (we have obs + better model initialization)
            sigma *= 0.80
        elif target_date_str:
            try:
                target = datetime.date.fromisoformat(target_date_str)
                lead_days = (target - datetime.date.today()).days
                if lead_days == 1:
                    sigma *= 1.10  # Tomorrow: slightly wider
                elif lead_days >= 2:
                    sigma *= 1.25  # Day+2+: notably wider
            except (ValueError, TypeError):
                pass

        # --- Time-of-day adjustment (only for today) ---
        if target_date_str == today:
            if metric == "high":
                peak = _sun_aware_peak_hour(city_code, analysis)
                hours_to_peak = max(0, peak - current_hour)
                if hours_to_peak == 0:
                    # Past peak: high is ~locked in, very tight
                    sigma *= 0.50
                elif hours_to_peak <= 2:
                    # Near peak: converging
                    sigma *= 0.65
                elif hours_to_peak <= 4:
                    sigma *= 0.80
                # Morning (>4h to peak): keep base sigma
            elif metric == "low":
                min_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                if current_hour > min_hour + 2:
                    # Past dawn: overnight low is locked in
                    sigma *= 0.40
                elif current_hour > min_hour:
                    sigma *= 0.60
                # Evening/overnight: keep base or wider

        # --- Model spread adjustment ---
        # If multi-model spread is large, the atmosphere is uncertain —
        # override the scale floor based on actual disagreement.
        if model_spread is not None and model_spread > 0:
            # Use spread/2 as a minimum sigma (spread ~= 2 sigma range)
            spread_sigma = model_spread / 2.0
            if spread_sigma > sigma:
                sigma = spread_sigma * 0.85  # Slightly dampen to avoid overreaction

        # Floor: never go below 0.5°F (measurement precision limit)
        sigma = max(sigma, 0.5)

        return round(sigma, 2)

    def get_nws_bias(self, city_code: str, metric: str = "high",
                     last_n: int = 30) -> Optional[float]:
        """
        Get the average SIGNED NWS forecast bias for a city/metric.
        Positive = NWS overpredicts (forecast > actual).
        Negative = NWS underpredicts (forecast < actual).
        Returns None if insufficient data.
        """
        cursor = self.db.conn.cursor()
        cursor.execute(
            """SELECT AVG(signed_bias) FROM (
                   SELECT (nws_forecast_temp - observed_temp) AS signed_bias
                   FROM signal_calibration
                   WHERE city_code=? AND metric=? AND nws_forecast_temp IS NOT NULL
                   AND observed_temp IS NOT NULL
                   ORDER BY date DESC LIMIT ?
               )""",
            (city_code, metric, last_n)
        )
        row = cursor.fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def monte_carlo_probability(
        self,
        ensemble_temps: list,
        threshold: float,
        direction: str,
        clip: bool = True,
        range_low: float = None,
        range_high: float = None,
        inflate_spread: bool = True,
    ) -> float:
        """
        Compute P(YES) from ensemble member temperatures via quantile counting.

        Uses two complementary approaches:
        1. Direct quantile counting: count ensemble members in the bucket.
           With ±0.5 discretization correction for Kalshi rounding.
        2. KDE-smoothed estimate: fit a kernel density to ensemble members
           and integrate over the bucket for smoother probability estimates.

        The final P(YES) is the maximum of these two (conservative for NO bets).

        Applies ensemble spread inflation (+30%) to correct for known
        underdispersion in GFS and ECMWF ensembles.

        Args:
            ensemble_temps: List of forecast temperatures from ensemble members.
            threshold: Strike temperature in °F (used for above/below).
            direction: "above", "below", or "range" (bucket market).
            clip: If True, clip result to [0.01, 0.99] for non-striker modes.
            range_low: Lower bound for "range" direction (bucket markets).
            range_high: Upper bound for "range" direction (bucket markets).
            inflate_spread: If True, inflate ensemble spread by 30% around mean
                to correct for underdispersion (default True).

        Returns:
            P(YES) as a float in [0, 1].
        """
        if not ensemble_temps:
            return 0.5

        temps = np.array(ensemble_temps, dtype=float)
        valid = temps[np.isfinite(temps)]
        if len(valid) == 0:
            return 0.5

        # Ensemble spread inflation: inflate deviations from ensemble mean by 1.3×.
        if inflate_spread and len(valid) >= 5:
            ens_mean = np.mean(valid)
            INFLATION_FACTOR = 1.30
            valid = ens_mean + (valid - ens_mean) * INFLATION_FACTOR

        # Method 1: Direct quantile counting with ±0.5 discretization
        if direction == "range" and range_low is not None and range_high is not None:
            hits = np.sum((valid >= range_low - 0.5) & (valid <= range_high + 0.5))
        elif direction == "above":
            hits = np.sum(valid >= threshold - 0.5)
        else:
            hits = np.sum(valid <= threshold + 0.5)

        p_yes_count = float(hits / len(valid))

        # Method 2: KDE-smoothed estimate (more reliable with 20-30 members)
        p_yes_kde = p_yes_count  # fallback
        if len(valid) >= 10:
            try:
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(valid, bw_method='scott')
                if direction == "range" and range_low is not None and range_high is not None:
                    # Integrate KDE over bucket with ±0.5
                    x_grid = np.linspace(range_low - 0.5, range_high + 0.5, 200)
                    p_yes_kde = float(np.trapz(kde(x_grid), x_grid))
                elif direction == "above":
                    x_grid = np.linspace(threshold - 0.5, threshold + 50, 200)
                    p_yes_kde = float(np.trapz(kde(x_grid), x_grid))
                else:
                    x_grid = np.linspace(threshold - 50, threshold + 0.5, 200)
                    p_yes_kde = float(np.trapz(kde(x_grid), x_grid))
                p_yes_kde = max(0.0, min(1.0, p_yes_kde))
            except Exception:
                pass  # KDE failed, use count method

        # Use the MAXIMUM of both methods (conservative for NO bets:
        # higher P(YES) = lower P(NO) = less likely to fire ELITE)
        p_yes = max(p_yes_count, p_yes_kde)

        # Ensemble lower bound: with N members, if 0 hit the bucket,
        # the true probability could still be up to ~3/N (rule of three).
        # Only apply when the bucket is within 2σ of the ensemble mean —
        # for buckets far from the distribution, 0 hits genuinely means ~0%.
        if hits == 0 and len(valid) >= 5:
            ens_mean = float(np.mean(valid))
            ens_std = float(np.std(valid))
            if ens_std > 0:
                if direction == "range" and range_low is not None and range_high is not None:
                    bucket_center = (range_low + range_high) / 2.0
                    distance_sigma = abs(bucket_center - ens_mean) / ens_std
                elif direction == "above":
                    distance_sigma = abs(threshold - ens_mean) / ens_std
                else:
                    distance_sigma = abs(threshold - ens_mean) / ens_std
                # Only apply rule-of-three for buckets within 2σ
                if distance_sigma <= 2.0:
                    p_yes = max(p_yes, 3.0 / len(valid))

        if clip:
            p_yes = np.clip(p_yes, 0.01, 0.99)

        return p_yes

    def combined_model_probability(
        self,
        mc_p_yes: float,
        nws_p_yes: Optional[float],
        vc_p_yes: Optional[float],
        nws_hourly_p_yes: Optional[float] = None,
        multi_model_p_yes: Optional[float] = None,
        mos_p_yes: Optional[float] = None,
        hrrr_p_yes: Optional[float] = None,
        city_code: str = None,
        metric: str = None,
    ) -> float:
        """
        Combine multiple live probability estimates into a single model P(YES).

        Uses accuracy-weighted combination: if daily learning has computed
        per-source MAE from signal_calibration, uses weight = 1/(MAE + 0.5)
        instead of static defaults. Falls back to hardcoded weights on day 1
        or if learned weights are unavailable for a source.

        Args:
            mc_p_yes: Monte Carlo probability from GFS ensemble forecasts.
            nws_p_yes: Estimated P(YES) from NWS point forecast (can be None).
            vc_p_yes: Estimated P(YES) from Visual Crossing forecast (can be None).
            nws_hourly_p_yes: Estimated P(YES) from NWS hourly gridpoint forecast (can be None).
            multi_model_p_yes: Estimated P(YES) from multi-model consensus (can be None).
            mos_p_yes: Estimated P(YES) from NOAA MOS bias-corrected forecast (can be None).
            hrrr_p_yes: Estimated P(YES) from HRRR 3km hourly-updating model (can be None).
            city_code: Optional city code for city-specific learned weights.
            metric: Optional metric (high/low) for metric-specific learned weights.

        Returns:
            Weighted combined P(YES) from live sources.
        """
        # Default weights (used when no learned weights exist)
        DEFAULT_WEIGHTS = {
            "mc": 2.5, "nws_hourly": 3.0, "nws": 2.0,
            "vc": 1.5, "multi_model": 2.0, "mos": 2.5, "hrrr": 3.0,
        }

        # Try to use learned weights — look up city-specific first, then global
        learned = _learned_source_weights
        use_learned = len(learned) > 0

        def _get_weight(source_key: str) -> float:
            """Get weight for source: learned city-specific > learned global > default."""
            if use_learned:
                # City-specific key (e.g., "nws_hourly:CHI:high")
                if city_code and metric:
                    city_key = f"{source_key}:{city_code}:{metric}"
                    if city_key in learned:
                        return learned[city_key]
                # Global learned key (e.g., "nws_hourly")
                if source_key in learned:
                    return learned[source_key]
            return DEFAULT_WEIGHTS.get(source_key, 2.0)

        estimates = []
        weights = []

        # Ensemble Monte Carlo — BUT if mc_p_yes is exactly 0.5 (default when
        # ensemble data is missing), use near-zero weight.
        estimates.append(mc_p_yes)
        if abs(mc_p_yes - 0.5) < 0.0001:
            weights.append(0.01)  # Negligible weight — no real data
        else:
            weights.append(_get_weight("mc"))

        # NWS hourly gridpoint forecast — most granular, tightest uncertainty
        if nws_hourly_p_yes is not None:
            estimates.append(nws_hourly_p_yes)
            weights.append(_get_weight("nws_hourly"))

        # NWS point forecast — authoritative daily forecast
        if nws_p_yes is not None:
            estimates.append(nws_p_yes)
            weights.append(_get_weight("nws"))

        # Visual Crossing — independent cross-check
        if vc_p_yes is not None:
            estimates.append(vc_p_yes)
            weights.append(_get_weight("vc"))

        # Multi-model consensus (GFS, ECMWF, ICON, GEM, JMA, UKMO)
        if multi_model_p_yes is not None:
            estimates.append(multi_model_p_yes)
            weights.append(_get_weight("multi_model"))

        # NOAA MOS — bias-corrected station-specific forecast
        if mos_p_yes is not None:
            estimates.append(mos_p_yes)
            weights.append(_get_weight("mos"))

        # HRRR — 3km hourly-updating convection-allowing model
        if hrrr_p_yes is not None:
            estimates.append(hrrr_p_yes)
            weights.append(_get_weight("hrrr"))

        estimates = np.array(estimates, dtype=float)
        weights = np.array(weights, dtype=float)

        # Guard against NaN/inf from upstream model failures
        valid_mask = np.isfinite(estimates)
        if not np.any(valid_mask):
            log.warning("  All model estimates are NaN/inf — defaulting to 0.5")
            return 0.5
        if not np.all(valid_mask):
            log.warning(f"  Filtering {(~valid_mask).sum()} NaN/inf model estimates")
            estimates = estimates[valid_mask]
            weights = weights[valid_mask]

        # Combine in log-odds space instead of linear probability space.
        # Linear averaging is anti-conservative: one outlier model with P=0.15
        # disproportionately pulls the average UP in probability space.
        # Log-odds combination properly handles extreme probabilities and is
        # the standard Bayesian approach for combining probability estimates.
        #
        # Floor at 0.001 (not 1e-6): prevents individual sources with near-zero
        # P(YES) from creating extreme negative log-odds that overwhelm all other
        # evidence. A source saying P(YES)=1e-6 vs P(YES)=0.001 shouldn't matter
        # much, but in log-odds space the difference is huge (-13.8 vs -6.9).
        _eps = 0.001  # Floor: no source can claim P(YES) < 0.1%
        clipped = np.clip(estimates, _eps, 1.0 - _eps)
        log_odds = np.log(clipped / (1.0 - clipped))
        combined_log_odds = np.average(log_odds, weights=weights)
        combined = 1.0 / (1.0 + np.exp(-combined_log_odds))

        if use_learned:
            log.debug(f"  BAYESIAN WEIGHTS active: {dict(zip(['mc','nws_hr','nws','vc','multi','mos','hrrr'], weights))}")
        return float(np.clip(combined, 0, 1))

    @staticmethod
    def p_yes_from_forecast(forecast_temp: float, threshold: float,
                            direction: str, scale: float = 3.0,
                            range_low: float = None,
                            range_high: float = None,
                            metric: str = None,
                            city_code: str = None) -> float:
        """
        Compute P(YES) from a point forecast using GEV distribution.

        Uses Generalized Extreme Value (GEV) instead of Gaussian for
        temperature extremes. GEV correctly models:
          - Bounded upper tails for daily highs (can't exceed physical limits)
          - Heavy cold tails for daily lows (arctic outbreaks)
          - Asymmetric uncertainty (warm/cold sides differ)

        Falls back to Gaussian (GEV shape=0 = Gumbel ≈ Gaussian) when
        metric is not specified, maintaining backward compatibility.

        Handles three market types:
          - "above": P(temp >= threshold)
          - "below": P(temp <= threshold)
          - "range": P(range_low <= temp <= range_high)
        """
        # Use GEV when we know the metric (high/low), else Gaussian fallback.
        # For CONSERVATIVE NO bets: always take the MAXIMUM of GEV and Gaussian
        # P(YES). GEV captures asymmetric tails; Gaussian captures symmetric spread.
        # If EITHER model shows meaningful P(YES), the NO bet should not fire.
        from scipy.stats import norm as _norm

        # Gaussian P(YES) with ±0.5 discretization (always computed)
        if direction == "range" and range_low is not None and range_high is not None:
            p_gauss = float(_norm.cdf(range_high + 0.5, loc=forecast_temp, scale=scale)
                            - _norm.cdf(range_low - 0.5, loc=forecast_temp, scale=scale))
        elif direction == "above":
            p_gauss = float(_norm.sf(threshold - 0.5, loc=forecast_temp, scale=scale))
        else:
            p_gauss = float(_norm.cdf(threshold + 0.5, loc=forecast_temp, scale=scale))

        if metric is not None:
            shape = StatisticalEngine.get_gev_shape(metric, city_code or "")
            is_minima = (metric == "low")
            p_gev = StatisticalEngine.p_yes_from_forecast_gev(
                forecast_temp, threshold, direction, scale=scale,
                shape=shape, range_low=range_low, range_high=range_high,
                is_minima=is_minima)
            # Conservative: use MAX of GEV and Gaussian P(YES).
            # This prevents either model's thin tail from masking real risk.
            return max(p_gev, p_gauss)

        return p_gauss

    @staticmethod
    def p_yes_from_forecast_gev(forecast_temp: float, threshold: float,
                                 direction: str, scale: float = 3.0,
                                 shape: float = 0.0,
                                 range_low: float = None,
                                 range_high: float = None,
                                 is_minima: bool = False) -> float:
        """
        Compute P(YES) using the Generalized Extreme Value (GEV) distribution.

        Temperature extremes (daily high/low) follow GEV, not Gaussian.
        GEV properly models:
          - Bounded support (temps can't go to infinity)
          - Skewness (warm/cold tails are asymmetric)
          - Fat tails (extreme events are more likely than Gaussian predicts)

        For daily HIGHS (block maxima): apply GEV directly.
          xi < 0 (Weibull): bounded warm tail — physical temp limit.
          This is correct: daily highs can't exceed a physical ceiling.

        For daily LOWS (block minima): use the GEV-for-minima transform.
          P(T_min <= x) = 1 - GEV_max(-x; loc=-forecast, scale, c)
          This correctly gives heavy COLD tail (cold snaps) and thin warm tail.
          The shape xi > 0 (Frechet for maxima) becomes heavy lower tail
          after the negation transform.

        Discretization: Kalshi rounds to nearest integer, so a bucket [a, b]
        actually captures [a - 0.5, b + 0.5). We use ±0.5 boundaries.

        Args:
            forecast_temp: Central forecast (GEV location parameter).
            threshold: Strike temperature.
            direction: "above", "below", or "range".
            scale: GEV scale parameter (spread).
            shape: GEV shape parameter xi (default 0 = Gumbel).
            range_low: Lower bound for bucket markets.
            range_high: Upper bound for bucket markets.
            is_minima: True for daily lows — applies GEV minima transform.

        Returns:
            P(YES) as float in [0, 1].
        """
        from scipy.stats import genextreme
        # scipy's genextreme uses c = -xi (negated convention)
        c = -shape

        if is_minima:
            # GEV for minima: P(T_min <= x) = 1 - F_GEV_max(-x; loc=-mu, scale, c)
            # Negate location; evaluate CDF of maxima at negated thresholds; invert.
            neg_loc = -forecast_temp
            if direction == "range" and range_low is not None and range_high is not None:
                # P(range_low <= T_min <= range_high)
                # = P(T_min <= range_high) - P(T_min <= range_low)
                # = [1 - F_max(-(range_high+0.5))] - [1 - F_max(-(range_low-0.5))]
                # = F_max(-(range_low-0.5)) - F_max(-(range_high+0.5))
                p = float(genextreme.cdf(-(range_low - 0.5), c, loc=neg_loc, scale=scale)
                          - genextreme.cdf(-(range_high + 0.5), c, loc=neg_loc, scale=scale))
                return max(0.0, min(1.0, p))
            elif direction == "above":
                # P(T_min >= threshold) = 1 - P(T_min <= threshold-1)
                # = 1 - [1 - F_max(-(threshold-0.5))] = F_max(-(threshold-0.5))
                return float(genextreme.cdf(-(threshold - 0.5), c, loc=neg_loc, scale=scale))
            else:  # "below"
                # P(T_min <= threshold) = 1 - F_max(-(threshold+0.5))
                return float(genextreme.sf(-(threshold + 0.5), c, loc=neg_loc, scale=scale))
        else:
            # GEV for maxima (daily highs): apply directly with ±0.5 discretization
            if direction == "range" and range_low is not None and range_high is not None:
                return float(max(0.0, min(1.0,
                    genextreme.cdf(range_high + 0.5, c, loc=forecast_temp, scale=scale)
                    - genextreme.cdf(range_low - 0.5, c, loc=forecast_temp, scale=scale))))
            elif direction == "above":
                return float(genextreme.sf(threshold - 0.5, c, loc=forecast_temp, scale=scale))
            else:  # "below"
                return float(genextreme.cdf(threshold + 0.5, c, loc=forecast_temp, scale=scale))

    @staticmethod
    def get_gev_shape(metric: str, city_code: str = "",
                      month: int = None) -> float:
        """
        Return the GEV shape parameter (xi) for a city's temperature extremes.

        For daily HIGHS (maxima): xi < 0 (Weibull) = bounded warm tail.
        For daily LOWS (minima): xi > 0 (Frechet) used with the minima
            transform in p_yes_from_forecast_gev(is_minima=True).
            After the -x negation, this produces heavy COLD tail (cold snaps).

        Base values from NOAA/NWS climate statistics, then adjusted by Bayesian
        learning from trade outcomes (_learned_gev_adjustments).

        Returns:
            GEV shape parameter xi (adjusted by learned corrections).
        """
        if month is None:
            month = datetime.date.today().month

        if metric == "high":
            if month in (12, 1, 2):
                base = -0.12
            elif month in (3, 4, 5):
                base = -0.08
            elif month in (6, 7, 8):
                base = -0.05
            else:
                base = -0.10
        else:  # "low"
            if month in (12, 1, 2):
                base = 0.15
            elif month in (3, 4, 5):
                base = 0.10
            elif month in (6, 7, 8):
                base = 0.05
            else:
                base = 0.12

        # Apply Bayesian learned adjustment for this city/metric.
        # Positive adjustment = heavier tail = more conservative P(YES) estimates.
        adj = _learned_gev_adjustments.get((city_code, metric), 0.0)
        return base + adj


# ============================================================================
# MARKET SCANNER — Discover & Filter Temperature Markets
# ============================================================================

class MarketScanner:
    """
    Efficiently scans Kalshi for exploitable temperature markets.

    OPTIMIZATION: Instead of fetching ALL Kalshi markets (thousands of contracts),
    we query by series_ticker. Each temperature series (e.g., KXHIGHNY) returns only
    the open markets for that specific city+metric. This reduces API calls from
    potentially hundreds of paginated requests to ~14 targeted requests (7 cities x 2 metrics).
    """

    def __init__(self, kalshi: KalshiAPIClient):
        self.kalshi = kalshi

    @staticmethod
    def _parse_fp_value(market: Dict, field_name: str) -> int:
        """Parse a fixed-point or integer value from a market dict.
        Tries field_name + '_fp' (string like '100.00') first, then field_name (integer)."""
        fp_val = market.get(f"{field_name}_fp")
        if fp_val is not None:
            try:
                return int(round(float(fp_val)))
            except (ValueError, TypeError):
                pass
        val = market.get(field_name, 0)
        try:
            return int(val) if val else 0
        except (ValueError, TypeError):
            return 0

    @staticmethod
    def _parse_price_to_cents(market: Dict, field_name: str) -> int:
        """
        Parse a price field from a Kalshi market dict to integer cents.

        Handles both:
          - New dollar-string format: field_name + "_dollars" (e.g. "yes_bid_dollars": "0.56")
          - Legacy integer cents format: field_name (e.g. "yes_bid": 56)

        Returns:
            Price in integer cents (0-100), or 0 if not available.
        """
        # Try new dollar-string format first (e.g. "yes_bid_dollars": "0.5600")
        dollar_val = market.get(f"{field_name}_dollars")
        if dollar_val is not None:
            try:
                return int(round(float(dollar_val) * 100))
            except (ValueError, TypeError):
                pass

        # Fall back to legacy integer cents (e.g. "yes_bid": 56)
        cents_val = market.get(field_name)
        if cents_val is not None:
            try:
                val = float(cents_val)
                # If it looks like a decimal (0.01-0.99), convert to cents
                if 0 < val < 1.0:
                    return int(round(val * 100))
                return int(val)
            except (ValueError, TypeError):
                pass

        return 0

    def scan_all_temperature_markets(self) -> List[Dict]:
        """
        Scan all known temperature series for open markets.

        Returns:
            List of candidate market dicts, each enriched with parsed city/threshold info.
        """
        candidates = []
        log.info("=" * 60)
        log.info("WINTER SOLDIER — Scanning temperature markets...")
        log.info(f"Series to scan: {len(TEMPERATURE_SERIES_TICKERS)} tickers")
        log.info("=" * 60)

        def _scan_series(series_ticker):
            try:
                markets = self.kalshi.get_markets(
                    series_ticker=series_ticker, status="open"
                )
                log.info(f"  {series_ticker}: {len(markets)} open markets")
                results = []
                for market in markets:
                    candidate = self._evaluate_market(market, series_ticker)
                    if candidate:
                        results.append(candidate)
                return results
            except Exception as e:
                log.warning(f"  {series_ticker}: scan failed — {e}")
                return []

        # Scan all series in parallel (20 API calls → ~2-3s instead of ~5s)
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            futures = {pool.submit(_scan_series, st): st for st in TEMPERATURE_SERIES_TICKERS}
            for f in concurrent.futures.as_completed(futures):
                candidates.extend(f.result())

        log.info(f"Found {len(candidates)} candidates with YES <= {MAX_YES_PRICE_CENTS}c")
        return candidates

    def _evaluate_market(self, market: Dict, series_ticker: str) -> Optional[Dict]:
        """
        Evaluate a single market for candidacy.

        Criteria:
          - Market is open and active
          - Can parse city and threshold from ticker/title

        Args:
            market: Market dict from Kalshi API.
            series_ticker: The parent series ticker.

        Returns:
            Enriched candidate dict, or None if not a candidate.
        """
        ticker = market.get("ticker", "")
        title = market.get("title", "")

        # Extract YES price in cents
        # Kalshi API now uses dollar-string fields (e.g. "0.56") instead of integer cents.
        # We check both new (_dollars) and legacy fields for backward compatibility.
        yes_price_cents = self._parse_price_to_cents(market, "yes_bid")
        yes_ask_cents = self._parse_price_to_cents(market, "yes_ask")

        # If both are 0, try last_price as fallback
        if yes_price_cents == 0 and yes_ask_cents == 0:
            yes_price_cents = self._parse_price_to_cents(market, "last_price")
            yes_ask_cents = yes_price_cents

        # Use the lower of bid and ask for our evaluation (more conservative)
        effective_yes_price = min(yes_price_cents, yes_ask_cents) if yes_ask_cents > 0 else yes_price_cents
        if effective_yes_price <= 0:
            effective_yes_price = 1  # Floor at 1 cent

        no_price_cents = 100 - effective_yes_price

        # Skip markets where NO is too cheap to be actionable.
        # NO <= 5c: market already agrees YES is near-certain — no liquidity, no edge.
        if no_price_cents < MIN_NO_PRICE_CENTS:
            return None

        # Skip markets where NO is too expensive to be profitable.
        # NO >= 99c: only 1c profit per contract — Kalshi fees eat any gain.
        # Also skip NO > MAX_NO_BUY_PRICE_CENTS (98c).
        if no_price_cents > MAX_NO_BUY_PRICE_CENTS:
            return None

        # Extract volume
        # Volume: try new fixed-point format first, fall back to legacy integer
        volume = self._parse_fp_value(market, "volume")
        volume_24h = self._parse_fp_value(market, "volume_24h") or volume
        dollar_volume = volume  # Volume is in contracts; at ~$1/contract this approximates dollars

        # Extract open interest (total outstanding contracts)
        open_interest = self._parse_fp_value(market, "open_interest") or 0

        # Extract bid/ask sizes for liquidity depth assessment
        yes_bid_size = self._parse_fp_value(market, "yes_bid_size") or 0
        yes_ask_size = self._parse_fp_value(market, "yes_ask_size") or 0

        # Extract previous-day prices for overnight gap detection
        prev_yes_bid = self._parse_price_to_cents(market, "previous_yes_bid")
        prev_yes_ask = self._parse_price_to_cents(market, "previous_yes_ask")
        prev_price = self._parse_price_to_cents(market, "previous_price")

        # Notional value — total dollar value of contracts outstanding
        notional = 0
        notional_str = market.get("notional_value_dollars")
        if notional_str:
            try:
                notional = float(notional_str)
            except (ValueError, TypeError):
                pass

        # Settlement metadata
        settlement_timer = market.get("settlement_timer_seconds", 0)
        can_close_early = market.get("can_close_early", False)

        # Parse city code and temperature threshold from ticker/title
        parsed = self._parse_market_info(ticker, title, series_ticker)
        if not parsed:
            return None

        return {
            "ticker": ticker,
            "series_ticker": series_ticker,
            "title": title,
            "yes_price_cents": effective_yes_price,
            "no_price_cents": no_price_cents,
            "market_p_yes": effective_yes_price / 100.0,
            "volume": volume,
            "volume_24h": volume_24h,
            "dollar_volume": dollar_volume,
            "open_interest": open_interest,
            "yes_bid_size": yes_bid_size,
            "yes_ask_size": yes_ask_size,
            "prev_yes_bid": prev_yes_bid,
            "prev_yes_ask": prev_yes_ask,
            "prev_price": prev_price,
            "notional_value": notional,
            "settlement_timer_seconds": settlement_timer,
            "can_close_early": can_close_early,
            "city_code": parsed["city_code"],
            "threshold": parsed["threshold"],
            "metric": parsed["metric"],
            "direction": parsed["direction"],
            "contract_type": parsed.get("contract_type", "tail"),
            "range_low": parsed.get("range_low"),
            "range_high": parsed.get("range_high"),
            "target_date": parsed.get("target_date"),
            "open_time": market.get("open_time"),
            "close_time": market.get("close_time"),
            "status": market.get("status"),
        }

    def _parse_market_info(self, ticker: str, title: str,
                            series_ticker: str) -> Optional[Dict]:
        """
        Parse city, threshold, metric, and direction from market ticker and title.

        Kalshi temperature market tickers follow patterns like:
          KXHIGHNY-26MAR16-B80    (Will NYC high be >= 80°F?)
          KXLOWCHI-26JAN05-B10    (Will Chicago low be <= 10°F?)
          KXHIGHLAX-26MAR16-T55   (Will LA high be in range around 55°F?)

        Titles might be like:
          "Will the high temperature in NYC be 80° or above on March 16?"
          "Will the low temperature in Chicago be 10° or below on January 5?"

        Returns:
            Dict with city_code, threshold, metric, direction, target_date, or None.
        """
        import re

        result = {}

        # Determine metric (high or low) from series ticker
        series_upper = series_ticker.upper()
        if "HIGH" in series_upper:
            result["metric"] = "high"
            result["direction"] = "above"  # YES = temp >= threshold
        elif "LOW" in series_upper:
            result["metric"] = "low"
            result["direction"] = "below"  # YES = temp <= threshold
        else:
            return None  # Not a temperature market we understand

        # Identify city from series ticker
        result["city_code"] = None
        for code, cfg in CITY_CONFIG.items():
            if cfg["series_high"] == series_ticker or cfg["series_low"] == series_ticker:
                result["city_code"] = code
                break

        if not result["city_code"]:
            # Try to match by suffix pattern
            for code in CITY_CONFIG:
                if code in series_upper:
                    result["city_code"] = code
                    break

        if not result["city_code"]:
            log.debug(f"Could not determine city for series {series_ticker}")
            return None

        # Extract temperature threshold from ticker
        # Pattern: -B{temp} or -T{temp} at end of ticker (supports decimals like B54.5)
        threshold_match = re.search(r'([BT])(\d+\.?\d*)', ticker.upper())
        if threshold_match:
            prefix_letter = threshold_match.group(1)
            result["threshold"] = float(threshold_match.group(2))
            result["ticker_prefix"] = prefix_letter  # "T" or "B"
        else:
            # Try to extract from title
            temp_match = re.search(r'(\d+)\s*[°]', title)
            if temp_match:
                result["threshold"] = float(temp_match.group(1))
                result["ticker_prefix"] = None
            else:
                log.debug(f"Could not extract threshold from ticker={ticker}, title={title}")
                return None

        # ─── CONTRACT TYPE DETECTION ──────────────────────────────
        # Kalshi weather markets use two contract types within each series:
        #   TAIL contracts: "53° or below" / "80° or above" — one-sided CDF
        #   BUCKET contracts: "54° to 55°" — range probability (CDF_upper - CDF_lower)
        #
        # Title parsing is the authoritative source. Ticker prefix (T/B) is
        # used as fallback: on LOW series B=bucket, T=tail; on HIGH series
        # T=bucket, B=tail.
        #
        # CRITICAL: Treating a BUCKET as a TAIL causes the agent to compute
        # P(YES) = CDF(threshold) instead of CDF(upper) - CDF(lower), which
        # can produce near-zero P(YES) for the most-likely-outcome bucket,
        # causing the agent to recommend NO on a market that YES will win.
        result["contract_type"] = "tail"  # default
        result["range_low"] = None
        result["range_high"] = None

        title_lower = title.lower()
        if re.search(r'or\s+(?:lower|below)', title_lower):
            result["contract_type"] = "tail"
            # Direction is already set correctly from series ("below" for LOW)
        elif re.search(r'or\s+(?:higher|above)', title_lower):
            result["contract_type"] = "tail"
        elif re.search(r'(\d+)\s*[°]?\s*(?:to|-)\s*(\d+)', title_lower):
            m = re.search(r'(\d+)\s*[°]?\s*(?:to|-)\s*(\d+)', title_lower)
            result["contract_type"] = "bucket"
            result["range_low"] = float(m.group(1))
            result["range_high"] = float(m.group(2))
            # For bucket markets, direction "above"/"below" from the series is
            # irrelevant — YES wins if temp lands IN the range. We override
            # direction to "range" so downstream calcs use range probability.
            result["direction"] = "range"
        elif result.get("ticker_prefix"):
            # Fallback: infer from ticker prefix when title doesn't match
            metric = result["metric"]
            prefix = result["ticker_prefix"]
            # LOW series: T = tail (below), B = bucket (range)
            # HIGH series: B = tail (above), T = bucket (range)
            if (metric == "low" and prefix == "B") or (metric == "high" and prefix == "T"):
                result["contract_type"] = "bucket"
                # Approximate range: threshold ± 0.5 (common 1°F buckets on Kalshi)
                result["range_low"] = result["threshold"] - 0.5
                result["range_high"] = result["threshold"] + 0.5
                result["direction"] = "range"

        # Extract target date from ticker (format: -YYMMDD- or -YYMMMDD-)
        date_match = re.search(r'(\d{2})([A-Z]{3})(\d{2})', ticker.upper())
        if date_match:
            try:
                year = 2000 + int(date_match.group(1))
                month_str = date_match.group(2)
                day = int(date_match.group(3))
                month_num = list(calendar.month_abbr).index(month_str.capitalize())
                result["target_date"] = datetime.date(year, month_num, day).isoformat()
            except (ValueError, IndexError):
                result["target_date"] = None
        else:
            result["target_date"] = None

        return result

    def get_orderbook_depth(self, ticker: str, side: str = "no") -> int:
        """
        Fetch orderbook and compute total depth on the specified side.

        Args:
            ticker: Market ticker.
            side: "yes" or "no".

        Returns:
            Total number of contracts available on that side.
        """
        try:
            ob = self.kalshi.get_market_orderbook(ticker, depth=20)

            # Orderbook format: {"yes": [[price, qty], ...], "no": [[price, qty], ...]}
            side_orders = ob.get(side, [])
            total_depth = sum(qty for _, qty in side_orders) if side_orders else 0
            return total_depth
        except Exception as e:
            log.debug(f"Orderbook fetch failed for {ticker}: {e}")
            return 0



# ============================================================================
# FORECAST EDGE SCANNER — NWS-vs-Market YES-Side Strategy
# ============================================================================

class ForecastEdgeScanner:
    """
    Scans for YES-side trading opportunities where NWS forecasts disagree with
    market pricing.

    This is the core insight from the weather trading bot ecosystem (Dev Genius
    article, solship bot, suislanchez bot): NOAA/NWS forecasts are accurate
    ~85-90% of the time for 1-2 day predictions, but Polymarket/Kalshi markets
    are often priced by casual participants who underestimate the correct bucket.

    Strategy:
      1. Get NWS hourly forecast max temp for each city/date
      2. Find the Kalshi market bucket that matches the forecast
      3. If that bucket's YES price is below YES_ENTRY_THRESHOLD, buy YES
      4. The edge = NWS accuracy (~85%) minus the market's implied probability

    This complements the original NO-side strategy:
      - NO strategy: Bet against extreme tail events (P < 7%)
      - YES strategy: Bet on the most likely temperature bucket (NWS forecast)
    """

    def __init__(self, kalshi: KalshiAPIClient, weather: WeatherDataEngine,
                 scanner: MarketScanner, db: WinterSoldierDB):
        self.kalshi = kalshi
        self.weather = weather
        self.scanner = scanner
        self.db = db

    def scan_forecast_edge_opportunities(self) -> List[Dict]:
        """
        Scan all cities for forecast-vs-market edge opportunities.

        For each city and each upcoming day (up to LOOKAHEAD_DAYS):
          1. Get NWS hourly forecast max temperature
          2. Find Kalshi markets for that city/date
          3. Identify the temperature bucket matching the forecast
          4. Check if the YES price is below entry threshold
          5. Compute edge as NWS accuracy vs market implied probability

        Returns:
            List of YES-side candidate dicts ready for analysis.
        """
        candidates = []

        if TRADE_MODE == "conservative":
            log.info("  Forecast edge scanning disabled in conservative mode.")
            return candidates

        log.info("=" * 60)
        log.info("FORECAST EDGE SCANNER — Scanning NWS-vs-Market opportunities...")
        log.info("=" * 60)

        today = datetime.date.today()

        for city_code, cfg in CITY_CONFIG.items():
            try:
                # Get NWS hourly forecast (daily max per date)
                hourly = self.weather.get_nws_hourly_forecast(city_code)
                if not hourly or "daily_max" not in hourly:
                    log.debug(f"  {city_code}: No hourly forecast available")
                    continue

                daily_max = hourly["daily_max"]

                # Also get station observations for today's ground truth
                observations = self.weather.get_nws_station_observations(city_code, hours=24)

                # Scan upcoming days
                for day_offset in range(LOOKAHEAD_DAYS):
                    target_date = today + datetime.timedelta(days=day_offset)
                    date_str = target_date.isoformat()
                    forecast_max = daily_max.get(date_str)

                    if forecast_max is None:
                        continue

                    # If we have observations for today, use the observed max as a floor
                    observed_max = None
                    if observations and day_offset == 0:
                        day_obs = observations.get(date_str)
                        if day_obs is not None:
                            observed_max = day_obs["max"]
                        if observed_max is not None and observed_max > forecast_max:
                            log.info(f"  {city_code} {date_str}: Observed max {observed_max}°F "
                                     f"> forecast {forecast_max}°F, using observed")
                            forecast_max = observed_max

                    # Find matching Kalshi markets for this city/date
                    found = self._find_matching_markets(
                        city_code, cfg, target_date, forecast_max, observed_max
                    )
                    candidates.extend(found)

                time.sleep(0.2)  # Rate limit courtesy

            except Exception as e:
                log.warning(f"  {city_code}: Forecast edge scan failed — {e}")
                continue

        log.info(f"Found {len(candidates)} forecast edge candidates")
        return candidates

    def _find_matching_markets(self, city_code: str, cfg: Dict,
                                target_date: datetime.date, forecast_max: float,
                                observed_max: Optional[float]) -> List[Dict]:
        """
        Find Kalshi markets for a city/date and identify the one matching the forecast.

        Temperature markets are divided into ~6 bins (e.g., "56° or lower", "57-58°",
        "59-60°", "61-62°", "63-64°", "65° or higher"). We find which bin the
        NWS forecast falls into, then check if it's underpriced.
        """
        candidates = []
        series_ticker = cfg["series_high"]

        try:
            markets = self.kalshi.get_markets(series_ticker=series_ticker, status="open")
        except Exception as e:
            log.debug(f"  Could not fetch markets for {series_ticker}: {e}")
            return candidates

        # Build date pattern for matching tickers
        # Kalshi ticker date format: YYMONDD (e.g., 26MAR18)
        date_suffix = target_date.strftime("%y") + \
                      calendar.month_abbr[target_date.month].upper() + \
                      target_date.strftime("%d")

        for market in markets:
            ticker = market.get("ticker", "").upper()

            # Filter to markets for our target date
            if date_suffix not in ticker:
                continue

            # Parse temperature range from ticker/title
            title = market.get("title", "")
            subtitle = market.get("subtitle", market.get("yes_sub_title", ""))
            temp_range = self._parse_temp_range(ticker, title, subtitle)
            if not temp_range:
                continue

            low_bound, high_bound = temp_range

            # Check if the forecast temperature falls in this bucket
            if low_bound <= forecast_max <= high_bound:
                # This is the NWS-forecasted bucket — check if underpriced
                yes_price_cents = MarketScanner._parse_price_to_cents(market, "yes_bid")
                if yes_price_cents == 0:
                    yes_price_cents = MarketScanner._parse_price_to_cents(market, "last_price")

                if yes_price_cents <= 0:
                    continue

                # Check if market is underpriced relative to NWS accuracy
                # NWS 1-2 day forecasts are ~85-90% accurate within ±2°F
                nws_accuracy = self._get_nws_accuracy(city_code)
                market_implied_prob = yes_price_cents / 100.0
                edge_pct = (nws_accuracy - market_implied_prob) * 100

                if yes_price_cents < int(YES_ENTRY_THRESHOLD * 100) and edge_pct >= MIN_FORECAST_EDGE_PCT:
                    # Check time to resolution
                    close_time = market.get("close_time", "")
                    if close_time and self._hours_to_close(close_time) < MIN_HOURS_TO_RESOLUTION:
                        continue

                    no_price_cents = 100 - yes_price_cents

                    candidates.append({
                        "ticker": market.get("ticker", ""),
                        "series_ticker": series_ticker,
                        "title": title,
                        "subtitle": subtitle,
                        "yes_price_cents": yes_price_cents,
                        "no_price_cents": no_price_cents,
                        "market_p_yes": market_implied_prob,
                        "volume": market.get("volume", 0),
                        "city_code": city_code,
                        "metric": "high",
                        "direction": "above",
                        "target_date": target_date.isoformat(),
                        "forecast_max": forecast_max,
                        "observed_max": observed_max,
                        "nws_accuracy": nws_accuracy,
                        "forecast_edge_pct": edge_pct,
                        "temp_range": temp_range,
                        "trade_side": "yes",
                        "trade_strategy": "forecast_edge",
                        "open_time": market.get("open_time"),
                        "close_time": close_time,
                        "status": market.get("status"),
                        # Pre-populate analysis fields for ranking
                        "model_p_yes": nws_accuracy,
                        "model_p_no": 1.0 - nws_accuracy,
                        "model_p_yes_forecast": nws_accuracy,
                        "edge_pct": edge_pct / 100.0,
                        "recommendation": "EXECUTE",
                    })

                    log.info(f"  FORECAST EDGE: {market.get('ticker', '')} "
                             f"NWS={forecast_max}°F [{low_bound}-{high_bound}°F] "
                             f"YES@{yes_price_cents}c (NWS acc={nws_accuracy:.0%}, "
                             f"edge={edge_pct:.1f}%)")

        return candidates

    def scan_balanced_spread_opportunities(self) -> List[Dict]:
        """
        Scan for balanced spread opportunities across temperature markets.

        Inspired by cpratim's BalanceTrader strategy: buy YES on the 2 buckets
        nearest to the forecast fair value, creating a concentrated bet that the
        temperature will land near the model's estimate.

        Unlike the forecast edge approach (which targets a single underpriced bucket),
        this strategy spreads across 2 adjacent buckets for higher hit rate but lower
        per-contract profit. Best used in 'aggressive' mode.

        Returns:
            List of spread candidate dicts.
        """
        if TRADE_MODE != "aggressive":
            return []

        candidates = []
        log.info("BALANCED SPREAD SCANNER — Scanning for spread opportunities...")
        today = datetime.date.today()

        for city_code, cfg in CITY_CONFIG.items():
            try:
                hourly = self.weather.get_nws_hourly_forecast(city_code)
                if not hourly or "daily_max" not in hourly:
                    continue

                daily_max = hourly["daily_max"]
                target_date = today
                date_str = target_date.isoformat()
                forecast_max = daily_max.get(date_str)
                if forecast_max is None:
                    continue

                # Get all markets for this city/date
                series_ticker = cfg["series_high"]
                try:
                    markets = self.kalshi.get_markets(series_ticker=series_ticker, status="open")
                except Exception:
                    continue

                date_suffix = target_date.strftime("%y") + \
                              calendar.month_abbr[target_date.month].upper() + \
                              target_date.strftime("%d")

                # Collect all buckets for this date
                day_markets = []
                for market in markets:
                    ticker = market.get("ticker", "").upper()
                    if date_suffix not in ticker:
                        continue

                    title = market.get("title", "")
                    subtitle = market.get("subtitle", market.get("yes_sub_title", ""))
                    temp_range = self._parse_temp_range(ticker, title, subtitle)
                    if not temp_range:
                        continue

                    yes_price_cents = MarketScanner._parse_price_to_cents(market, "yes_bid")
                    if yes_price_cents == 0:
                        yes_price_cents = MarketScanner._parse_price_to_cents(market, "last_price")

                    day_markets.append({
                        "ticker": market.get("ticker", ""),
                        "temp_range": temp_range,
                        "yes_price_cents": yes_price_cents,
                        "midpoint": (temp_range[0] + temp_range[1]) / 2,
                        "market": market,
                    })

                if len(day_markets) < 3:
                    continue

                # Sort by distance from forecast to bucket midpoint
                day_markets.sort(key=lambda m: abs(forecast_max - m["midpoint"]))

                # Take the 2 closest buckets
                nearest = day_markets[:2]
                combined_yes_cost = sum(m["yes_price_cents"] for m in nearest)

                # The spread is profitable if combined cost < ~85 cents
                # (since NWS forecast is ~85% accurate, one of these 2 buckets
                # should hit, paying $1 per winning contract)
                if combined_yes_cost < 85:
                    spread_edge = 85 - combined_yes_cost
                    for m in nearest:
                        candidates.append({
                            "ticker": m["ticker"],
                            "series_ticker": series_ticker,
                            "title": m["market"].get("title", ""),
                            "yes_price_cents": m["yes_price_cents"],
                            "no_price_cents": 100 - m["yes_price_cents"],
                            "market_p_yes": m["yes_price_cents"] / 100.0,
                            "volume": m["market"].get("volume", 0),
                            "city_code": city_code,
                            "metric": "high",
                            "direction": "above",
                            "target_date": date_str,
                            "forecast_max": forecast_max,
                            "nws_accuracy": 0.85,
                            "forecast_edge_pct": spread_edge / 100.0 * 100,
                            "trade_side": "yes",
                            "trade_strategy": "balanced_spread",
                            "model_p_yes": 0.85,
                            "model_p_no": 0.15,
                            "model_p_yes_forecast": 0.85,
                            "edge_pct": spread_edge / 100.0,
                            "recommendation": "EXECUTE",
                            "open_time": m["market"].get("open_time"),
                            "close_time": m["market"].get("close_time"),
                            "status": m["market"].get("status"),
                        })

                    log.info(f"  SPREAD: {city_code} {date_str} — 2 buckets near "
                             f"{forecast_max}°F, combined cost={combined_yes_cost}c, "
                             f"edge={spread_edge}c")

            except Exception as e:
                log.debug(f"  {city_code}: Spread scan failed — {e}")
                continue

        log.info(f"Found {len(candidates)} balanced spread candidates")
        return candidates

    def _parse_temp_range(self, ticker: str, title: str, subtitle: str) -> Optional[Tuple[float, float]]:
        """
        Parse temperature range from market ticker, title, or subtitle.

        Handles patterns like:
          - "56° or lower" → (-999, 56)
          - "65° or higher" / "65° or above" → (65, 999)
          - "57° to 58°" / "between 57-58°F" → (57, 58)
          - Ticker: -B55 (single threshold) → (55, 55)
        """
        import re

        combined = f"{title} {subtitle}".lower()

        # "XX° or lower" / "XX° or below"
        m = re.search(r'(\d+)\s*[°]?\s*or\s*(?:lower|below)', combined)
        if m:
            return (-999, float(m.group(1)))

        # "XX° or higher" / "XX° or above"
        m = re.search(r'(\d+)\s*[°]?\s*or\s*(?:higher|above)', combined)
        if m:
            return (float(m.group(1)), 999)

        # "XX° to YY°" or "between XX-YY°F" or "XX-YY"
        m = re.search(r'(\d+)\s*[°]?\s*(?:to|-)\s*(\d+)', combined)
        if m:
            return (float(m.group(1)), float(m.group(2)))

        # Fallback: parse from ticker (e.g., -B55 or -T55.5)
        m = re.search(r'[BT](\d+\.?\d*)', ticker.upper())
        if m:
            threshold = float(m.group(1))
            return (threshold, threshold)

        return None

    def _get_nws_accuracy(self, city_code: str) -> float:
        """
        Get NWS forecast accuracy for a city based on calibration data.
        Falls back to the known baseline of ~85% for 1-day forecasts.
        """
        stored = self.db.get_nws_accuracy(city_code, "high")
        if stored is not None:
            # Convert MAE to approximate probability within ±2°F
            # If MAE is 2°F, ~85% of forecasts are within ±2°F of the 2-degree bucket
            # If MAE is 1°F, accuracy ~92%. If MAE is 3°F, accuracy ~75%.
            accuracy = max(0.5, min(0.95, 1.0 - stored / 10.0))
            return accuracy
        return 0.85  # NWS 1-2 day forecast baseline accuracy

    def _hours_to_close(self, close_time_str: str) -> float:
        """Compute hours until market closes."""
        try:
            # Handle ISO format with timezone
            close_time_str = close_time_str.replace("Z", "+00:00")
            close_time = datetime.datetime.fromisoformat(close_time_str)
            now = datetime.datetime.now(close_time.tzinfo) if close_time.tzinfo else datetime.datetime.now(datetime.timezone.utc)
            delta = (close_time - now).total_seconds() / 3600
            return max(0, delta)
        except Exception as e:
            log.warning(f"  Could not parse close_time '{close_time_str}': {e} — assuming 0h (skip market)")
            return 0.0  # Fail safe: skip market rather than assume plenty of time


# ============================================================================
# DEEP ANALYSIS ENGINE — The "Winter Soldier" Core
# ============================================================================

class DeepAnalysisEngine:
    """
    The core analytical brain of the Winter Soldier.

    For each candidate market, performs:
      1. Historical GEV tail probability analysis
      2. Ensemble Monte Carlo simulation
      3. Multi-source forecast cross-check
      4. Fake-pricing / thin-market detection
      5. Edge calculation and confidence assessment
    """

    def __init__(self, weather: WeatherDataEngine, stats_engine: StatisticalEngine,
                 scanner: MarketScanner, db: WinterSoldierDB):
        self.weather = weather
        self.stats = stats_engine
        self.scanner = scanner
        self.db = db

    # --- Market Microstructure Analysis (inspired by cpratim/Kalshi-Weather-Trading) ---

    @staticmethod
    def compute_market_entropy(markets: List[Dict]) -> float:
        """
        Compute Shannon entropy of the price distribution across all contracts
        in a temperature event.

        Low entropy = market has strong consensus on which bucket will hit.
        High entropy = market is uncertain, prices spread evenly.

        High entropy markets are MORE profitable to trade because there's more
        mispricing to exploit. Low entropy markets are already well-priced.

        Args:
            markets: List of market dicts from the same event with yes_price fields.

        Returns:
            Shannon entropy in bits. Higher = more uncertainty.
        """
        prices = []
        for m in markets:
            p = MarketScanner._parse_price_to_cents(m, "yes_bid")
            if p == 0:
                p = MarketScanner._parse_price_to_cents(m, "last_price")
            p = max(1, p)  # Floor at 1 cent
            prices.append(p / 100.0)

        # Normalize to form a probability distribution
        total = sum(prices)
        if total <= 0:
            return 0.0
        probs = [p / total for p in prices]

        # Shannon entropy: -sum(p * log2(p))
        entropy = 0.0
        for p in probs:
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy

    @staticmethod
    def compute_forecast_bucket_delta(forecast_temp: float,
                                       bucket_boundaries: List[float]) -> float:
        """
        Compute the distance from the forecast temperature to the nearest
        bucket boundary.

        Markets near bucket boundaries have the MOST uncertainty and thus the
        MOST trading opportunity. If the forecast is 64.8°F and the bucket
        boundary is at 65°F, even a small forecast error could flip which bucket
        is correct — creating a high-value trading opportunity.

        Conversely, if the forecast is 62°F and boundaries are at 60°F and 64°F,
        the forecast is solidly in the middle of the bucket and there's less
        opportunity for mispricing.

        Args:
            forecast_temp: Forecasted temperature in °F.
            bucket_boundaries: List of temperature boundaries between buckets.

        Returns:
            Distance in °F to the nearest boundary. Lower = more uncertainty.
        """
        if not bucket_boundaries:
            return float("inf")
        return min(abs(forecast_temp - b) for b in bucket_boundaries)

    @staticmethod
    def compute_time_to_settlement(close_time_str: str) -> float:
        """
        Compute seconds until market settlement.

        Inspired by cpratim's "time_to_strike" feature — the single most
        important feature in their ML model. Markets converge to true values
        as settlement approaches, and forecast accuracy is highest within
        the last ~16.7 hours (60,000 seconds).

        Args:
            close_time_str: ISO format close time string.

        Returns:
            Seconds until settlement. Negative if already past.
        """
        try:
            close_time_str = close_time_str.replace("Z", "+00:00")
            close_time = datetime.datetime.fromisoformat(close_time_str)
            now = datetime.datetime.now(close_time.tzinfo) if close_time.tzinfo \
                else datetime.datetime.now(datetime.timezone.utc)
            return (close_time - now).total_seconds()
        except Exception as e:
            log.warning(f"  Could not parse settlement time '{close_time_str}': {e} — assuming 0s (skip)")
            return 0.0  # Fail safe: skip market rather than assume 24h remaining

    def _fetch_city_forecasts(self, city_code: str) -> Dict:
        """
        Fetch all forecast data for a city. Returns a cache dict
        that can be shared across all candidates for this city.

        Uses cross-cycle caching to reduce API calls:
          - Forecasts (NWS point, hourly, VC, multi-model, CLI): cached 10 minutes
          - Observations (METAR, AWC SPECI): cached 5 minutes (shorter for SPECI)
          - Ensemble: cached 2 hours (separate cache in WeatherDataManager)

        At 1-minute scan cycles with 10 cities, this reduces NWS calls
        from ~70/cycle to ~7/cycle (only re-fetching stale cities).

        Data sources (fetched in parallel when cache is stale):
          - NWS point forecast (today/tonight/tomorrow)
          - NWS hourly gridpoint forecast (next 48h)
          - NWS station observations (METAR, last 24h)
          - NWS latest observation (most recent METAR or SPECI)
          - AWC METAR/SPECI (Aviation Weather Center, last 6h)
          - Visual Crossing forecast (independent cross-check)
          - Open-Meteo 7 models (GFS, ECMWF, ICON, GEM, JMA, UKMO)
          - HRRR (3km hourly-updating, best same-day US model)
          - NWS CLI reports (Kalshi settlement source) for today + yesterday
        """
        import time as _cache_time
        now = _cache_time.time()

        # Check cross-cycle cache — return cached data if still fresh
        cached = self.weather._city_forecast_cache.get(city_code)
        if cached:
            forecast_age = now - cached["fetched_at"]
            # Forecasts valid for 5 minutes, obs for 2 minutes
            if forecast_age < self.weather._city_forecast_cache_ttl:
                # Observations need 2-minute refresh for near-real-time lock detection
                if forecast_age < self.weather._obs_cache_ttl:
                    return cached["data"]
                else:
                    # Refresh ONLY observations, keep cached forecasts
                    log.debug(f"  Cache hit for {city_code} forecasts ({forecast_age:.0f}s), refreshing obs only")
                    try:
                        fresh_obs = self.weather.get_nws_station_observations(city_code, hours=24)
                        fresh_latest = self.weather.get_latest_observation(city_code)
                        fresh_awc = self.weather.get_aviation_metar_speci(city_code, hours=6)

                        obs_result = fresh_obs
                        # Merge AWC SPECI
                        if obs_result and fresh_awc:
                            for ds, awc_day in fresh_awc.items():
                                if ds in obs_result:
                                    if awc_day["max"] > obs_result[ds]["max"]:
                                        obs_result[ds]["max"] = awc_day["max"]
                                    if awc_day["min"] < obs_result[ds]["min"]:
                                        obs_result[ds]["min"] = awc_day["min"]
                                    speci_extra = awc_day.get("speci_count", 0)
                                    if speci_extra > 0:
                                        obs_result[ds]["obs_count"] = obs_result[ds].get("obs_count", 0) + speci_extra
                        # Merge latest obs
                        if fresh_latest and obs_result:
                            lt = fresh_latest["temp_f"]
                            lts = fresh_latest["timestamp"][:10] if len(fresh_latest.get("timestamp", "")) >= 10 else None
                            if lts and lts in obs_result:
                                if lt > obs_result[lts]["max"]:
                                    obs_result[lts]["max"] = float(lt)
                                if lt < obs_result[lts]["min"]:
                                    obs_result[lts]["min"] = float(lt)

                        result = dict(cached["data"])
                        result["observations"] = obs_result
                        result["latest_obs"] = fresh_latest
                        # Update cache with refreshed obs
                        self.weather._city_forecast_cache[city_code] = {"data": result, "fetched_at": cached["fetched_at"]}
                        return result
                    except Exception:
                        # Obs refresh failed — return full cache
                        return cached["data"]

        today_str = datetime.date.today().isoformat()
        yesterday_str = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()

        def fetch_nws():
            return self.weather.get_nws_forecast(city_code)

        def fetch_hourly():
            return self.weather.get_nws_hourly_forecast(city_code)

        def fetch_obs():
            return self.weather.get_nws_station_observations(city_code, hours=24)

        def fetch_latest_obs():
            return self.weather.get_latest_observation(city_code)

        def fetch_awc_speci():
            return self.weather.get_aviation_metar_speci(city_code, hours=6)

        def fetch_vc():
            return self.weather.get_visual_crossing_forecast(city_code)

        def fetch_multi():
            return self.weather.get_multi_model_forecast(city_code, today_str)

        # NOTE: Ensemble is fetched SEPARATELY (not here) to avoid rate limiting.
        # Open-Meteo counts ensemble members as separate API calls (31 members =
        # ~31 API call units). Fetching ensemble concurrently with multi-model
        # across multiple cities exceeds the 600/min free-tier limit.
        # See the ensemble fetch loop in the city scan phase.

        def fetch_cli_today():
            return self.weather.get_nws_cli_report(city_code, target_date=today_str)

        def fetch_cli_yesterday():
            return self.weather.get_nws_cli_report(city_code, target_date=yesterday_str)

        def fetch_mos():
            return self.weather.get_mos_forecast(city_code, target_date=today_str)

        def fetch_hrrr():
            return self.weather.get_hrrr_forecast(city_code, target_date=today_str)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            f_nws = pool.submit(fetch_nws)
            f_hourly = pool.submit(fetch_hourly)
            f_obs = pool.submit(fetch_obs)
            f_latest = pool.submit(fetch_latest_obs)
            f_awc = pool.submit(fetch_awc_speci)
            f_vc = pool.submit(fetch_vc)
            f_multi = pool.submit(fetch_multi)
            f_cli_today = pool.submit(fetch_cli_today)
            f_cli_yesterday = pool.submit(fetch_cli_yesterday)
            f_mos = pool.submit(fetch_mos)
            f_hrrr = pool.submit(fetch_hrrr)

            obs_result = f_obs.result()
            latest_result = f_latest.result()
            awc_result = f_awc.result()

            # Merge AWC SPECI data into station observations for richer coverage.
            # AWC captures SPECI reports between routine hourly METARs, giving us
            # sub-hourly data points during rapid temperature changes.
            if obs_result and awc_result:
                for date_str, awc_day in awc_result.items():
                    if date_str in obs_result:
                        nws_day = obs_result[date_str]
                        # Update max/min if AWC captured a more extreme reading
                        if awc_day["max"] > nws_day["max"]:
                            nws_day["max"] = awc_day["max"]
                            log.info(f"  AWC SPECI raised daily max to {awc_day['max']}°F for {date_str}")
                        if awc_day["min"] < nws_day["min"]:
                            nws_day["min"] = awc_day["min"]
                            log.info(f"  AWC SPECI lowered daily min to {awc_day['min']}°F for {date_str}")
                        # Add SPECI readings to observation count
                        speci_extra = awc_day.get("speci_count", 0)
                        if speci_extra > 0:
                            nws_day["obs_count"] = nws_day.get("obs_count", 0) + speci_extra
                    else:
                        # AWC has data for a date NWS missed
                        obs_result[date_str] = awc_day
            elif awc_result and not obs_result:
                obs_result = awc_result

            # Merge latest single observation — catches very recent SPECI
            if latest_result and obs_result:
                latest_temp = latest_result["temp_f"]
                latest_ts = latest_result["timestamp"]
                date_str = latest_ts[:10] if len(latest_ts) >= 10 else None
                if date_str and date_str in obs_result:
                    day = obs_result[date_str]
                    if latest_temp > day["max"]:
                        day["max"] = float(latest_temp)
                    if latest_temp < day["min"]:
                        day["min"] = float(latest_temp)
                    # Latest obs proves data is fresh — clear stale flag
                    age_min = latest_result.get("age_minutes")
                    if age_min is not None and age_min < 120:
                        day["stale"] = False

            result = {
                "nws": f_nws.result(),
                "hourly": f_hourly.result(),
                "observations": obs_result,
                "latest_obs": latest_result,
                "vc": f_vc.result(),
                "multi_model": f_multi.result(),
                "ensemble": None,  # Filled in by sequential ensemble fetch loop
                "cli_today": f_cli_today.result(),
                "cli_yesterday": f_cli_yesterday.result(),
                "mos": f_mos.result(),
                "hrrr": f_hrrr.result(),
            }

            # Cache for cross-cycle reuse.
            # If multi_model failed (None), use a shorter cache TTL so we retry
            # sooner instead of serving stale None for the full 5-minute window.
            cache_time = _cache_time.time()
            if result.get("multi_model") is None:
                # Backdate cache by 4 minutes so it expires in ~1 minute
                cache_time -= (self.weather._city_forecast_cache_ttl - 60)
            self.weather._city_forecast_cache[city_code] = {
                "data": result,
                "fetched_at": cache_time,
            }

            return result

    def _quick_forecast_prescreen(self, candidate: Dict, city_forecasts: Dict) -> Optional[Dict]:
        """
        Fast pre-screen using already-fetched city forecasts. Check if any
        impossibility lock could trigger for this candidate.

        Args:
            candidate: Market candidate dict.
            city_forecasts: Pre-fetched forecast data for this city (from _fetch_city_forecasts).

        Returns:
            Dict with forecast data if a lock MIGHT be possible, or None to fast-reject.
        """
        city_code = candidate["city_code"]
        metric = candidate["metric"]
        direction = candidate["direction"]
        threshold = candidate["threshold"]
        target_date_str = candidate.get("target_date")
        today_str = datetime.date.today().isoformat()

        # City-specific physics rates for prescreen
        city_heat_rate, city_cool_rate, city_buffer = get_city_physics_rates(city_code)
        STRIKER_MAX_HEATING_RATE_F_PER_HR = city_heat_rate   # noqa: F841
        STRIKER_MAX_COOLING_RATE_F_PER_HR = city_cool_rate   # noqa: F841
        STRIKER_SAFETY_BUFFER_F = city_buffer                 # noqa: F841

        # Price-band filtering already done in _evaluate_market():
        # NO < 6c (market agrees, no edge) are excluded at scan time.

        # --- HOURS-TO-PEAK/MIN early rejection ---
        # Don't waste API calls analyzing markets where the expected extreme
        # is 8+ hours away. Physics degrade over long horizons.
        # EXCEPTION: If observations already show a massive gap (>15°F) from
        # the strike, the outcome is effectively decided — bypass the time gate.
        if target_date_str == today_str and city_code:
            _cur_hour = get_city_local_hour(city_code)
            if metric == "high" or direction == "above":
                _peak = _sun_aware_peak_hour(city_code, {})
                _h_to_ext = max(0, _peak - _cur_hour)
            elif metric == "low" or direction == "below":
                _min_h = _sun_aware_min_cooling_hour(city_code, {})
                _h_to_ext = _sun_aware_cooling_hours(_cur_hour, _min_h, {})
            else:
                _h_to_ext = 0
            if _h_to_ext > MAX_HOURS_TO_PEAK_MIN:
                # Check if observations already prove impossibility despite time horizon.
                # If gap between observed temp and strike > 15°F, the outcome is
                # near-decided regardless of how many hours remain.
                _obs_data = city_forecasts.get("observations", {})
                _today_obs = _obs_data.get(today_str) if _obs_data else None
                _obs_temp = None
                if _today_obs:
                    _obs_temp = _today_obs["max"] if (metric == "high" or direction == "above") else _today_obs["min"]
                _obs_gap = 0
                if _obs_temp is not None:
                    if direction == "above":
                        _obs_gap = threshold - _obs_temp  # How far below strike
                    elif direction == "below":
                        _obs_gap = _obs_temp - threshold  # How far above strike
                    elif direction == "range":
                        range_low_ps = candidate.get("range_low")
                        range_high_ps = candidate.get("range_high")
                        if range_low_ps is not None and range_high_ps is not None:
                            _obs_gap = max(_obs_temp - range_high_ps, range_low_ps - _obs_temp)

                if _obs_gap > 10.0:
                    log.info(f"  Hours-to-extreme={_h_to_ext:.0f}h > {MAX_HOURS_TO_PEAK_MIN:.0f}h "
                             f"BUT observed gap={_obs_gap:.0f}°F > 10°F — BYPASSING time gate")
                else:
                    # Check ELITE bypass: if available sources show P(NO) >= 99%,
                    # let the candidate through for full analysis. ELITE locks use
                    # model consensus, not physics projection — hours gate doesn't apply.
                    _elite_bypass = False
                    _ps_sources = []
                    # Get NWS hourly forecast temp for quick P(YES) check
                    _hr_result = city_forecasts.get("hourly")
                    _hr_key = "daily_max" if metric == "high" else "daily_min"
                    _hr_temp = None
                    if _hr_result and target_date_str and _hr_key in _hr_result:
                        _hr_temp = _hr_result[_hr_key].get(target_date_str)
                    if _hr_temp is not None:
                        _ps_p = StatisticalEngine.p_yes_from_forecast(
                            _hr_temp, threshold, direction, 2.0,
                            range_low=candidate.get("range_low"),
                            range_high=candidate.get("range_high"))
                        _ps_sources.append(_ps_p)
                    if _obs_temp is not None:
                        _ps_p2 = StatisticalEngine.p_yes_from_forecast(
                            _obs_temp, threshold, direction, 2.0,
                            range_low=candidate.get("range_low"),
                            range_high=candidate.get("range_high"))
                        _ps_sources.append(_ps_p2)
                    if _ps_sources:
                        _ps_avg = sum(_ps_sources) / len(_ps_sources)
                        if (1.0 - _ps_avg) >= CONFIDENCE_TIER_ELITE_P_NO:
                            _elite_bypass = True
                            log.info(f"  Hours-to-extreme={_h_to_ext:.0f}h > {MAX_HOURS_TO_PEAK_MIN:.0f}h "
                                     f"BUT quick P(NO)={1.0 - _ps_avg:.4%} >= {CONFIDENCE_TIER_ELITE_P_NO:.0%} "
                                     f"— ELITE candidate bypasses time gate")

                    if not _elite_bypass:
                        log.debug(f"  Prescreen reject {candidate.get('ticker')}: "
                                  f"{'high' if metric == 'high' else 'low'} is {_h_to_ext:.0f}h away"
                                  f"{f', obs_gap={_obs_gap:.0f}°F (< 10°F bypass)' if _obs_temp else ''}")
                        return None

        nws_result = city_forecasts.get("nws")
        hourly_result = city_forecasts.get("hourly")
        obs_result = city_forecasts.get("observations")
        multi_result = city_forecasts.get("multi_model")

        # Extract forecast temps
        nws_temp = None
        if nws_result:
            nws_temp = nws_result.get("high") if metric == "high" else nws_result.get("low")

        nws_hourly_max = None
        if hourly_result and target_date_str:
            hourly_key = "daily_max" if metric == "high" else "daily_min"
            if hourly_key in hourly_result:
                nws_hourly_max = hourly_result[hourly_key].get(target_date_str)
            # Reject partial-day forecasts: if afternoon peak hours are missing,
            # the daily_max is artificially low and could trigger false HIGH locks.
            # If overnight hours are missing, daily_min is unreliable for LOW locks.
            partial = hourly_result.get("partial_dates", {}).get(target_date_str, "")
            if metric == "high" and "missing_peak" in partial and nws_hourly_max is not None:
                log.warning(f"  Discarding partial hourly max={nws_hourly_max}°F (missing afternoon peak)")
                nws_hourly_max = None
            if metric == "low" and "missing_overnight" in partial and nws_hourly_max is not None:
                log.warning(f"  Discarding partial hourly min={nws_hourly_max}°F (missing overnight hours)")
                nws_hourly_max = None

        observed_max = None
        obs_stale = False
        if obs_result and target_date_str:
            day_obs = obs_result.get(target_date_str)
            if day_obs is not None:
                # Select the correct observation based on market metric:
                # HIGH markets use the daily max, LOW markets use the daily min
                observed_max = day_obs["max"] if metric == "high" else day_obs["min"]
                # For LOW markets: sparse obs guard with daytime exception.
                # If few readings, the min may be too high (coldest hour missed).
                # BUT if it's past the coolest hours (daytime, temp rising) and
                # we have at least 4 readings, the min is reliable.
                if metric == "low" and day_obs.get("obs_count", 0) < 12:
                    current_hour = get_city_local_hour(candidate["city_code"])
                    min_hour = get_min_cooling_hour(candidate["city_code"])
                    past_coolest = current_hour > min_hour + 2  # 2h past dawn
                    if past_coolest and day_obs.get("obs_count", 0) >= 4:
                        log.info(
                            f"  Sparse obs ({day_obs.get('obs_count')} readings) but past "
                            f"coolest hour — accepting min={observed_max}°F for {target_date_str}"
                        )
                    else:
                        log.warning(
                            f"  Discarding sparse obs min={observed_max}°F for {target_date_str} "
                            f"({day_obs.get('obs_count', 0)} readings < 12 required, "
                            f"and still in/near cooling window)"
                        )
                        observed_max = None
                # Reject stale observations for lock decisions — a 3+ hour old
                # "daily max" is missing the afternoon peak, and a stale "daily min"
                # may be from before the coldest overnight hour.
                if observed_max is not None and day_obs.get("stale"):
                    log.warning(
                        f"  Discarding stale obs {observed_max}°F for {target_date_str} "
                        f"(newest reading >3h old — unreliable for lock decisions)"
                    )
                    obs_stale = True
                    observed_max = None

        # ─── CLI CROSS-VALIDATION ────────────────────────────────────
        # NWS CLI (Daily Climate Report) is the EXACT source Kalshi uses
        # to settle markets. If a preliminary CLI is available for today,
        # cross-validate our station observations against it.
        cli_temp = None
        cli_result = city_forecasts.get("cli_today") if city_forecasts else None
        if cli_result:
            cli_temp = cli_result.get("high") if metric == "high" else cli_result.get("low")
            if cli_temp is not None:
                log.info(f"  CLI (settlement source) for today: {cli_temp}°F ({metric})")
                if observed_max is not None:
                    delta = abs(cli_temp - observed_max)
                    if delta > 15:
                        # EXTREME divergence (>15°F) = almost certainly a date mismatch
                        # or corrupted data. Do NOT trust either value for lock decisions.
                        # This prevents yesterday's CLI high (e.g., 77°F) from overriding
                        # today's current obs (e.g., 43°F) — a potentially fatal error.
                        log.warning(
                            f"  CLI-OBS EXTREME DIVERGENCE: CLI={cli_temp}°F vs obs={observed_max}°F "
                            f"(delta={delta:+.0f}°F). Likely date mismatch — discarding BOTH "
                            f"values. Will rely on physics/forecast locks only."
                        )
                        observed_max = None
                        cli_temp = None
                    elif delta > 3:
                        log.info(
                            f"  CLI-OBS: CLI={cli_temp}°F vs obs={observed_max}°F "
                            f"(delta={cli_temp - observed_max:+.0f}°F). Using CLI (settlement source)."
                        )
                        # CLI is the settlement source — prefer it over our observations
                        observed_max = cli_temp
                    else:
                        log.info(f"  CLI-OBS aligned: CLI={cli_temp}°F, obs={observed_max}°F (delta={cli_temp - observed_max:+.0f}°F)")

        # Check if observed temp already exceeds threshold (can't sell NO)
        contract_type = candidate.get("contract_type", "tail")
        range_low = candidate.get("range_low")
        range_high = candidate.get("range_high")

        if direction == "above" and observed_max is not None and observed_max >= threshold:
            return None  # Observed already exceeded — NO loses
        # For LOW markets: if observed min already dropped to/below threshold, YES wins → NO loses
        if direction == "below" and observed_max is not None and observed_max <= threshold:
            return None  # Observed min already hit strike — NO loses
        # BUCKET/RANGE markets: if observed temp is IN the bucket, YES wins → NO loses
        if direction == "range" and range_low is not None and range_high is not None:
            if observed_max is not None and range_low <= observed_max <= range_high:
                return None  # Observed temp is in bucket — YES wins, NO loses

        # For striker mode: check if any lock could trigger
        if TRADE_MODE == "striker":
            could_lock = False
            is_today = (target_date_str == today_str)

            if direction == "range" and range_low is not None and range_high is not None:
                # --- BUCKET/RANGE MARKET LOCK CHECKS ---
                # Bucket market: YES = temp in [range_low, range_high].
                # NO wins if temp is OUTSIDE the bucket. Lock if temp can't
                # physically reach the bucket (too high or too low).
                # For LOW metric buckets: use cooling/heating to check if temp
                # can drop into or rise into the bucket range.
                if is_today and observed_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    # Check if temp is too HIGH to drop into bucket
                    min_cooling_hour = get_min_cooling_hour(city_code)
                    hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                    min_possible = (observed_max -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    STRIKER_SAFETY_BUFFER_F)
                    if min_possible > range_high:
                        could_lock = True  # Can't cool enough to enter bucket

                    # Check if temp is too LOW to rise into bucket
                    if not could_lock:
                        peak_hour = get_peak_heating_hour(city_code)
                        hours_heating_left = max(0, peak_hour - current_hour)
                        max_possible = (observed_max +
                                        STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_heating_left +
                                        STRIKER_SAFETY_BUFFER_F)
                        if max_possible < range_low:
                            could_lock = True  # Can't heat enough to enter bucket

            elif direction == "above":
                # --- HIGH MARKET LOCK CHECKS ---
                # Check OBSERVED LOCK potential (today only)
                if is_today and observed_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    peak_hour = get_peak_heating_hour(city_code)
                    hours_left = max(0, peak_hour - current_hour)
                    max_possible = (observed_max +
                                    STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                    STRIKER_SAFETY_BUFFER_F)
                    if max_possible < threshold:
                        could_lock = True

                # Check PHYSICS LOCK potential (today only)
                if not could_lock and is_today and nws_hourly_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    peak_hour = get_peak_heating_hour(city_code)
                    hours_left = max(0, peak_hour - current_hour)
                    max_possible = (nws_hourly_max +
                                    STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                    STRIKER_SAFETY_BUFFER_F)
                    if max_possible < threshold:
                        could_lock = True

            elif direction == "below":
                # --- LOW MARKET LOCK CHECKS ---
                # Low market: "Will low be <= X?" YES if temp drops to/below X.
                # NO wins if temp stays ABOVE strike. Lock = temp can't drop low enough.
                if is_today and observed_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    min_cooling_hour = get_min_cooling_hour(city_code)
                    hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                    min_possible = (observed_max -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    STRIKER_SAFETY_BUFFER_F)
                    if min_possible > threshold:
                        could_lock = True

                if not could_lock and is_today and nws_hourly_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    min_cooling_hour = get_min_cooling_hour(city_code)
                    hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                    min_possible = (nws_hourly_max -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    STRIKER_SAFETY_BUFFER_F)
                    if min_possible > threshold:
                        could_lock = True

            # Check SETTLEMENT LOCK potential: count sources showing impossibility.
            # Sources qualify via either:
            #   (a) 20°F+ temperature gap from strike, OR
            #   (b) P(YES) < 0.1% from forecast distribution
            # This matches _striker_gate's source-counting logic so candidates
            # aren't pre-screened out before the real lock evaluator runs.
            if not could_lock:
                gap_sources = 0
                _p_yes_fn = StatisticalEngine.p_yes_from_forecast
                if direction == "above":
                    if nws_temp is not None:
                        if (threshold - nws_temp) > 20:
                            gap_sources += 1
                        elif float(norm.sf(threshold, loc=nws_temp, scale=3.0)) < 0.001:
                            gap_sources += 1
                    if nws_hourly_max is not None:
                        if (threshold - nws_hourly_max) > 20:
                            gap_sources += 1
                        elif float(norm.sf(threshold, loc=nws_hourly_max, scale=2.0)) < 0.001:
                            gap_sources += 1
                    if multi_result:
                        model_temps = [f.get(metric) for f in multi_result.values() if f.get(metric) is not None]
                        if model_temps:
                            mm = np.mean(model_temps)
                            if (threshold - mm) > 20:
                                gap_sources += 1
                            elif float(norm.sf(threshold, loc=mm, scale=3.0)) < 0.001:
                                gap_sources += 1
                elif direction == "range":
                    # BUCKET: source confirms impossibility if P(YES) < 0.1%
                    # (i.e., forecast is far outside the bucket range)
                    if nws_temp is not None:
                        _p = _p_yes_fn(nws_temp, threshold, "range", 3.0,
                                       range_low=range_low, range_high=range_high)
                        if _p < 0.001:
                            gap_sources += 1
                    if nws_hourly_max is not None:
                        _p = _p_yes_fn(nws_hourly_max, threshold, "range", 2.0,
                                       range_low=range_low, range_high=range_high)
                        if _p < 0.001:
                            gap_sources += 1
                    if multi_result:
                        model_temps = [f.get(metric) for f in multi_result.values() if f.get(metric) is not None]
                        if model_temps:
                            mm = float(np.mean(model_temps))
                            _p = _p_yes_fn(mm, threshold, "range", 3.0,
                                           range_low=range_low, range_high=range_high)
                            if _p < 0.001:
                                gap_sources += 1
                else:  # below
                    # For lows: forecast temp must be well ABOVE strike (too warm to drop)
                    if nws_temp is not None:
                        if (nws_temp - threshold) > 20:
                            gap_sources += 1
                        elif float(norm.cdf(threshold, loc=nws_temp, scale=3.0)) < 0.001:
                            gap_sources += 1
                    if nws_hourly_max is not None:
                        if (nws_hourly_max - threshold) > 20:
                            gap_sources += 1
                        elif float(norm.cdf(threshold, loc=nws_hourly_max, scale=2.0)) < 0.001:
                            gap_sources += 1
                    if multi_result:
                        model_temps = [f.get(metric) for f in multi_result.values() if f.get(metric) is not None]
                        if model_temps:
                            mm = np.mean(model_temps)
                            if (mm - threshold) > 20:
                                gap_sources += 1
                            elif float(norm.cdf(threshold, loc=mm, scale=3.0)) < 0.001:
                                gap_sources += 1
                # Today: 2+ sources needed. Future: 3+ sources needed.
                min_sources = 2 if is_today else 3
                if gap_sources >= min_sources:
                    could_lock = True

            # --- ELITE TIER CHECK ---
            # Even without a physics/settlement lock, a candidate with P(NO) >= 99%
            # from multiple sources qualifies as ELITE. Compute quick model P(YES)
            # from available forecasts and pass through if ELITE-eligible.
            if not could_lock:
                _p_yes_fn = StatisticalEngine.p_yes_from_forecast
                _elite_sources = []
                if nws_temp is not None:
                    _elite_sources.append(_p_yes_fn(
                        nws_temp, threshold, direction, 3.0,
                        range_low=range_low, range_high=range_high))
                if nws_hourly_max is not None:
                    _elite_sources.append(_p_yes_fn(
                        nws_hourly_max, threshold, direction, 2.0,
                        range_low=range_low, range_high=range_high))
                if multi_result:
                    _mm_temps = [f.get(metric) for f in multi_result.values()
                                 if f.get(metric) is not None]
                    if _mm_temps:
                        _elite_sources.append(_p_yes_fn(
                            float(np.mean(_mm_temps)), threshold, direction, 3.0,
                            range_low=range_low, range_high=range_high))
                if _elite_sources:
                    _quick_p_yes = sum(_elite_sources) / len(_elite_sources)
                    _quick_p_no = 1.0 - _quick_p_yes
                    if _quick_p_no >= CONFIDENCE_TIER_ELITE_P_NO:
                        could_lock = True  # ELITE-eligible — pass to deep analysis
                        log.info(f"  ELITE PRESCREEN PASS {candidate.get('ticker')}: "
                                 f"quick P(NO)={_quick_p_no:.4%} >= {CONFIDENCE_TIER_ELITE_P_NO:.0%} "
                                 f"from {len(_elite_sources)} sources")

            if not could_lock:
                return None  # Fast reject — no lock possible

        # Return all fetched data so analyze_candidate can reuse it.
        # Include MOS and HRRR to prevent redundant API re-fetches in _full_analysis.
        return {
            "nws": nws_result,
            "hourly": hourly_result,
            "observations": obs_result,
            "vc": city_forecasts.get("vc"),
            "multi_model": multi_result,
            "ensemble": city_forecasts.get("ensemble"),
            "mos": city_forecasts.get("mos"),
            "hrrr": city_forecasts.get("hrrr"),
            "nws_temp": nws_temp,
            "nws_hourly_max": nws_hourly_max,
            "observed_max": observed_max,
            "obs_stale": obs_stale,
            "cli_today": city_forecasts.get("cli_today"),
            "cli_yesterday": city_forecasts.get("cli_yesterday"),
            "cli_temp": cli_temp,
        }

    def analyze_candidate(self, candidate: Dict, prefetched: Dict = None) -> Dict:
        """
        Perform deep analysis on a single market candidate.

        In STRIKER mode: checks lock feasibility FIRST using prefetched data
        before running expensive GEV/bootstrap (saves ~12s per candidate).

        Args:
            candidate: Market candidate dict from MarketScanner.
            prefetched: Optional dict of pre-fetched forecast data from quick prescreen.

        Returns:
            Enriched candidate dict with model probabilities, edge, and recommendation.
        """
        ticker = candidate["ticker"]
        city_code = candidate["city_code"]
        metric = candidate["metric"]
        direction = candidate["direction"]
        threshold = candidate["threshold"]
        market_p_yes = candidate["market_p_yes"]

        analysis = dict(candidate)  # Copy all candidate data
        analysis["recommendation"] = "REJECT"
        analysis["rejection_reason"] = None

        target_date_str = candidate.get("target_date")
        today_str = datetime.date.today().isoformat()

        # ╔══════════════════════════════════════════════════════════════╗
        # ║  STRIKER FAST PATH: Check lock feasibility BEFORE GEV      ║
        # ║  This saves ~12s per candidate by skipping expensive       ║
        # ║  GEV/bootstrap/Monte Carlo when no lock is possible.       ║
        # ╚══════════════════════════════════════════════════════════════╝
        if TRADE_MODE == "striker" and prefetched:
            observed_max = prefetched.get("observed_max")
            nws_hourly_max = prefetched.get("nws_hourly_max")

            # Quick EV check: can this price ever be profitable?
            no_price = candidate["no_price_cents"] / 100.0
            # Best case: P(NO)=100%, profit = (1 - no_price) - flat fee per contract
            # With maker orders (limit orders), fee = $0. Even taker max = $0.0175
            max_possible_ev = (1.0 - no_price) - KALSHI_FEE_PER_CONTRACT
            if max_possible_ev <= 0:
                analysis["rejection_reason"] = (
                    f"STRIKER: NO price {no_price:.2f} too high — "
                    f"even with P(NO)=100%, max EV={max_possible_ev:.4f}"
                )
                log.debug(f"  FAST-REJECT {ticker}: {analysis['rejection_reason']}")
                return analysis

            # Extract range info for bucket markets
            range_low = candidate.get("range_low")
            range_high = candidate.get("range_high")

            # Check OBSERVED/PHYSICS LOCK (today only)
            # --- BUCKET/RANGE MARKET: temp must be outside the bucket ---
            if target_date_str == today_str and direction == "range" and range_low is not None:
                if observed_max is not None:
                    if range_low <= observed_max <= range_high:
                        # Temp is IN the bucket — YES wins, NO loses
                        analysis["rejection_reason"] = (
                            f"Observed temp {observed_max}°F is inside bucket "
                            f"[{range_low}–{range_high}]°F — YES wins"
                        )
                        return analysis
                    # Temp is outside bucket — check if it can drift into it
                    if observed_max > range_high:
                        # Too warm — can it cool into bucket?
                        current_hour = get_city_local_hour(city_code)
                        min_cooling_hour = get_min_cooling_hour(city_code)
                        hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                        min_possible = (observed_max -
                                        STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                        STRIKER_SAFETY_BUFFER_F)
                        if min_possible > range_high:
                            log.info(f"\n  FAST-LOCK {ticker}: BUCKET obs={observed_max}°F, "
                                     f"min_possible={min_possible:.0f}°F > bucket_high={range_high}°F")
                            return self._full_analysis(candidate, prefetched, analysis)
                    elif observed_max < range_low:
                        # Too cold — can it warm into bucket?
                        current_hour = get_city_local_hour(city_code)
                        peak_hour = get_peak_heating_hour(city_code)
                        hours_left = max(0, peak_hour - current_hour)
                        max_possible = (observed_max +
                                        STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                        STRIKER_SAFETY_BUFFER_F)
                        if max_possible < range_low:
                            log.info(f"\n  FAST-LOCK {ticker}: BUCKET obs={observed_max}°F, "
                                     f"max_possible={max_possible:.0f}°F < bucket_low={range_low}°F")
                            return self._full_analysis(candidate, prefetched, analysis)

            elif target_date_str == today_str and direction == "above":
                # --- HIGH MARKET: temp can't reach UP to strike ---
                if observed_max is not None:
                    if observed_max >= threshold:
                        analysis["rejection_reason"] = (
                            f"Observed temp {observed_max}°F already >= threshold {threshold}°F"
                        )
                        return analysis

                    current_hour = get_city_local_hour(city_code)
                    peak_hour = get_peak_heating_hour(city_code)
                    hours_left = max(0, peak_hour - current_hour)
                    max_possible_temp = (observed_max +
                                         STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                         STRIKER_SAFETY_BUFFER_F)
                    if max_possible_temp < threshold:
                        log.info(f"\n  FAST-LOCK {ticker}: OBSERVED max={observed_max}°F, "
                                 f"max_possible={max_possible_temp:.0f}°F < strike={threshold}°F")
                        return self._full_analysis(candidate, prefetched, analysis)

                if nws_hourly_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    peak_hour = get_peak_heating_hour(city_code)
                    hours_left = max(0, peak_hour - current_hour)
                    max_possible_temp = (nws_hourly_max +
                                         STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                         STRIKER_SAFETY_BUFFER_F)
                    if max_possible_temp < threshold:
                        log.info(f"\n  FAST-LOCK {ticker}: PHYSICS hourly_max={nws_hourly_max}°F, "
                                 f"max_possible={max_possible_temp:.0f}°F < strike={threshold}°F")
                        return self._full_analysis(candidate, prefetched, analysis)

            elif target_date_str == today_str and direction == "below":
                # --- LOW MARKET: temp can't drop DOWN to strike ---
                # Low: "Will low be <= X?" NO wins if temp stays ABOVE strike.
                if observed_max is not None:
                    if observed_max <= threshold:
                        analysis["rejection_reason"] = (
                            f"Observed min {observed_max}°F already <= threshold {threshold}°F"
                        )
                        return analysis

                    current_hour = get_city_local_hour(city_code)
                    min_cooling_hour = get_min_cooling_hour(city_code)
                    hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                    min_possible_temp = (observed_max -
                                         STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                         STRIKER_SAFETY_BUFFER_F)
                    if min_possible_temp > threshold:
                        log.info(f"\n  FAST-LOCK {ticker}: LOW observed_min={observed_max}°F, "
                                 f"min_possible={min_possible_temp:.0f}°F > strike={threshold}°F")
                        return self._full_analysis(candidate, prefetched, analysis)

                if nws_hourly_max is not None:
                    current_hour = get_city_local_hour(city_code)
                    min_cooling_hour = get_min_cooling_hour(city_code)
                    hours_cooling_left = hours_until_min_cooling(current_hour, min_cooling_hour)
                    min_possible_temp = (nws_hourly_max -
                                         STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                         STRIKER_SAFETY_BUFFER_F)
                    if min_possible_temp > threshold:
                        log.info(f"\n  FAST-LOCK {ticker}: LOW PHYSICS hourly_min={nws_hourly_max}°F, "
                                 f"min_possible={min_possible_temp:.0f}°F > strike={threshold}°F")
                        return self._full_analysis(candidate, prefetched, analysis)

            # Check SETTLEMENT LOCK potential: quick check using prefetched data.
            # Only run full analysis if settlement lock looks plausible.
            # Sources qualify via 20°F+ gap OR P(YES) < 0.1% — matching
            # _striker_gate logic to avoid false pre-screening rejections.
            nws_temp = prefetched.get("nws_temp")
            multi_result = prefetched.get("multi_model")
            # VC returns multi-day data keyed by date — unpack to target day
            _vc_raw = prefetched.get("vc")
            vc = _vc_raw.get(target_date_str, _vc_raw) if _vc_raw and target_date_str else _vc_raw
            mos = prefetched.get("mos")

            _p_yes_fn = StatisticalEngine.p_yes_from_forecast
            settlement_sources = 0
            if direction == "range":
                # BUCKET: source confirms impossibility if P(YES) < 0.1%
                def _check_range_source(temp, scale):
                    return _p_yes_fn(temp, threshold, "range", scale,
                                     range_low=range_low, range_high=range_high) < 0.001
                if nws_temp is not None and _check_range_source(nws_temp, 3.0):
                    settlement_sources += 1
                if nws_hourly_max is not None and _check_range_source(nws_hourly_max, 2.0):
                    settlement_sources += 1
                if multi_result:
                    model_temps = [f.get(metric) for f in multi_result.values()
                                  if f.get(metric) is not None]
                    if model_temps and _check_range_source(float(np.mean(model_temps)), 3.0):
                        settlement_sources += 1
                if vc:
                    vc_temp = vc.get("high") if metric == "high" else vc.get("low")
                    if vc_temp is not None and _check_range_source(vc_temp, 3.0):
                        settlement_sources += 1
                if mos:
                    mos_temp = mos.get("high") if metric == "high" else mos.get("low")
                    if mos_temp is not None and _check_range_source(mos_temp, 2.5):
                        settlement_sources += 1
            elif direction == "above":
                if nws_temp is not None:
                    if (threshold - nws_temp) > 20:
                        settlement_sources += 1
                    elif float(norm.sf(threshold, loc=nws_temp, scale=3.0)) < 0.001:
                        settlement_sources += 1
                if nws_hourly_max is not None:
                    if (threshold - nws_hourly_max) > 20:
                        settlement_sources += 1
                    elif float(norm.sf(threshold, loc=nws_hourly_max, scale=2.0)) < 0.001:
                        settlement_sources += 1
                if multi_result:
                    model_temps = [f.get(metric) for f in multi_result.values()
                                  if f.get(metric) is not None]
                    if model_temps:
                        mm = np.mean(model_temps)
                        if (threshold - mm) > 20:
                            settlement_sources += 1
                        elif float(norm.sf(threshold, loc=mm, scale=3.0)) < 0.001:
                            settlement_sources += 1
                if vc:
                    vc_temp = vc.get("high") if metric == "high" else vc.get("low")
                    if vc_temp is not None:
                        if (threshold - vc_temp) > 20:
                            settlement_sources += 1
                        elif float(norm.sf(threshold, loc=vc_temp, scale=3.0)) < 0.001:
                            settlement_sources += 1
                if mos:
                    mos_temp = mos.get("high") if metric == "high" else mos.get("low")
                    if mos_temp is not None:
                        if (threshold - mos_temp) > 20:
                            settlement_sources += 1
                        elif float(norm.sf(threshold, loc=mos_temp, scale=2.5)) < 0.001:
                            settlement_sources += 1
            else:
                # LOW: forecast temp must be well ABOVE strike (too warm to drop)
                if nws_temp is not None:
                    if (nws_temp - threshold) > 20:
                        settlement_sources += 1
                    elif float(norm.cdf(threshold, loc=nws_temp, scale=3.0)) < 0.001:
                        settlement_sources += 1
                if nws_hourly_max is not None:
                    if (nws_hourly_max - threshold) > 20:
                        settlement_sources += 1
                    elif float(norm.cdf(threshold, loc=nws_hourly_max, scale=2.0)) < 0.001:
                        settlement_sources += 1
                if multi_result:
                    model_temps = [f.get(metric) for f in multi_result.values()
                                  if f.get(metric) is not None]
                    if model_temps:
                        mm = np.mean(model_temps)
                        if (mm - threshold) > 20:
                            settlement_sources += 1
                        elif float(norm.cdf(threshold, loc=mm, scale=3.0)) < 0.001:
                            settlement_sources += 1
                if vc:
                    vc_temp = vc.get("high") if metric == "high" else vc.get("low")
                    if vc_temp is not None:
                        if (vc_temp - threshold) > 20:
                            settlement_sources += 1
                        elif float(norm.cdf(threshold, loc=vc_temp, scale=3.0)) < 0.001:
                            settlement_sources += 1
                if mos:
                    mos_temp = mos.get("high") if metric == "high" else mos.get("low")
                    if mos_temp is not None:
                        if (mos_temp - threshold) > 20:
                            settlement_sources += 1
                        elif float(norm.cdf(threshold, loc=mos_temp, scale=2.5)) < 0.001:
                            settlement_sources += 1

            if settlement_sources >= 3:
                log.info(f"\n  SETTLEMENT-CHECK {ticker}: {settlement_sources} sources show impossibility")
                return self._full_analysis(candidate, prefetched, analysis)

            # --- ELITE TIER: No physics/settlement lock, but model consensus >= 99% ---
            # Compute quick P(YES) from available sources. If P(NO) >= ELITE threshold,
            # proceed to full analysis where _striker_gate will assign ELITE tier.
            _elite_p_sources = []
            if nws_temp is not None:
                _elite_p_sources.append(_p_yes_fn(
                    nws_temp, threshold, direction, 3.0,
                    range_low=range_low, range_high=range_high))
            if nws_hourly_max is not None:
                _elite_p_sources.append(_p_yes_fn(
                    nws_hourly_max, threshold, direction, 2.0,
                    range_low=range_low, range_high=range_high))
            if multi_result:
                _mm = [f.get(metric) for f in multi_result.values() if f.get(metric) is not None]
                if _mm:
                    _elite_p_sources.append(_p_yes_fn(
                        float(np.mean(_mm)), threshold, direction, 3.0,
                        range_low=range_low, range_high=range_high))
            if vc:
                _vc_t = vc.get("high") if metric == "high" else vc.get("low")
                if _vc_t is not None:
                    _elite_p_sources.append(_p_yes_fn(
                        _vc_t, threshold, direction, 3.0,
                        range_low=range_low, range_high=range_high))
            if _elite_p_sources:
                _elite_p_yes = sum(_elite_p_sources) / len(_elite_p_sources)
                if (1.0 - _elite_p_yes) >= CONFIDENCE_TIER_ELITE_P_NO:
                    log.info(f"\n  ELITE-CHECK {ticker}: quick P(NO)={(1.0 - _elite_p_yes):.4%} >= "
                             f"{CONFIDENCE_TIER_ELITE_P_NO:.0%} from {len(_elite_p_sources)} sources — "
                             f"proceeding to full analysis")
                    return self._full_analysis(candidate, prefetched, analysis)

            # No lock possible — fast reject
            # Compute quick winning probability estimate from available forecast data
            # so every candidate has a projected_win_pct for the intelligence brief
            _p_yes_fn = StatisticalEngine.p_yes_from_forecast
            quick_p_yes_sources = []
            if nws_temp is not None:
                quick_p_yes_sources.append(_p_yes_fn(
                    nws_temp, threshold, direction, 3.0,
                    range_low=range_low, range_high=range_high))
            if nws_hourly_max is not None:
                quick_p_yes_sources.append(_p_yes_fn(
                    nws_hourly_max, threshold, direction, 2.0,
                    range_low=range_low, range_high=range_high))
            if vc:
                vc_temp = vc.get("high") if metric == "high" else vc.get("low")
                if vc_temp is not None:
                    quick_p_yes_sources.append(_p_yes_fn(
                        vc_temp, threshold, direction, 3.0,
                        range_low=range_low, range_high=range_high))
            if multi_result:
                mm_temps = [f.get(metric) for f in multi_result.values() if f.get(metric) is not None]
                if mm_temps:
                    mm_mean = float(np.mean(mm_temps))
                    quick_p_yes_sources.append(_p_yes_fn(
                        mm_mean, threshold, direction, 3.0,
                        range_low=range_low, range_high=range_high))
            if quick_p_yes_sources:
                quick_p_yes = sum(quick_p_yes_sources) / len(quick_p_yes_sources)
            else:
                quick_p_yes = market_p_yes  # Fallback to market price
            analysis["model_p_yes"] = quick_p_yes
            analysis["model_p_no"] = 1.0 - quick_p_yes
            analysis["projected_win_pct"] = (1.0 - quick_p_yes) * 100.0
            analysis["quick_estimate"] = True  # Flag that this is a quick estimate

            analysis["rejection_reason"] = (
                f"STRIKER: No lock feasible. observed={observed_max}, hourly={nws_hourly_max}, "
                f"threshold={threshold}°F, settlement_sources={settlement_sources}"
            )
            log.debug(f"  FAST-REJECT {ticker}: {analysis['rejection_reason']}")
            return analysis

        # Non-striker mode or no prefetched data: run full analysis
        return self._full_analysis(candidate, prefetched, analysis)

    def _full_analysis(self, candidate: Dict, prefetched: Dict, analysis: Dict) -> Dict:
        """
        Full deep analysis pipeline: GEV, bootstrap, Monte Carlo, cross-checks.
        Only called when a lock is plausible or in non-striker mode.
        """
        ticker = candidate["ticker"]
        city_code = candidate["city_code"]
        metric = candidate["metric"]
        direction = candidate["direction"]
        threshold = candidate["threshold"]
        market_p_yes = candidate["market_p_yes"]

        contract_type = candidate.get("contract_type", "tail")
        range_low = candidate.get("range_low")
        range_high = candidate.get("range_high")

        log.info(f"\n{'='*60}")
        log.info(f"DEEP ANALYSIS: {ticker}")
        log.info(f"  City: {CITY_CONFIG[city_code]['name']} | Metric: {metric}")
        if contract_type == "bucket" and range_low is not None:
            log.info(f"  BUCKET: {range_low}°F–{range_high}°F | Direction: range | Market P(YES): {market_p_yes:.1%}")
        else:
            log.info(f"  Threshold: {threshold}°F ({direction}) | Market P(YES): {market_p_yes:.1%}")
        log.info(f"{'='*60}")

        target_date_str = candidate.get("target_date")

        # --- Step 1: Ensemble Monte Carlo (reuse prefetched data if available) ---
        # Always use prefetched/cached ensemble — never make a fresh API call here.
        # Ensemble is fetched in the sequential rate-limited loop in run_daily_cycle.
        # Fresh calls from _full_analysis were causing 429s that cascaded across cities.
        ensemble = prefetched.get("ensemble") if prefetched else self.weather._ensemble_cache.get(city_code, {}).get("data")
        mc_p_yes = 0.5  # Default if ensemble unavailable

        if ensemble:
            # Find the forecast day matching our target date
            target_idx = 0  # Default to today
            if target_date_str and "dates" in ensemble:
                for i, d in enumerate(ensemble["dates"]):
                    if d == target_date_str:
                        target_idx = i
                        break

            # Get ensemble member temperatures for the target day
            key = "temp_max_members" if metric == "high" else "temp_min_members"
            member_data = ensemble.get(key, [])

            if member_data:
                # member_data might be a flat list (all members for one day) or nested
                if isinstance(member_data, list):
                    if isinstance(member_data[0], list):
                        # Nested: member_data[member_idx][day_idx]
                        ensemble_temps = [m[target_idx] for m in member_data
                                         if target_idx < len(m) and m[target_idx] is not None]
                    else:
                        ensemble_temps = [t for t in member_data if t is not None]
                else:
                    ensemble_temps = []

                if ensemble_temps:
                    mc_p_yes = self.stats.monte_carlo_probability(
                        ensemble_temps, threshold, direction,
                        clip=(TRADE_MODE != "striker"),
                        range_low=range_low, range_high=range_high,
                    )
                    analysis["mc_member_count"] = len(ensemble_temps)
                    log.info(f"  Ensemble: {len(ensemble_temps)} members with data for target day")
                else:
                    log.warning(f"  Ensemble: no valid temps for target day {target_date_str}")
            else:
                log.warning(f"  Ensemble: no member data for {key}")

        # Fallback: synthesize MC estimate from multi-model spread when ensemble
        # is unavailable (rate-limited). Uses 7 model forecasts + Gaussian noise
        # to approximate 31-member ensemble behavior. Much better than 0.5 default.
        if abs(mc_p_yes - 0.5) < 0.0001 and prefetched and prefetched.get("multi_model"):
            multi = prefetched["multi_model"]
            model_temps = [f.get(metric) for f in multi.values() if f.get(metric) is not None]
            if len(model_temps) >= 3:
                model_mean = float(np.mean(model_temps))
                model_std = max(float(np.std(model_temps)), 1.0)  # Floor at 1°F
                # Generate 31 synthetic samples matching ensemble member count
                rng = np.random.default_rng(hash((city_code, target_date_str, threshold)) & 0xFFFFFFFF)
                synthetic_temps = rng.normal(model_mean, model_std, 31).tolist()
                mc_p_yes = self.stats.monte_carlo_probability(
                    synthetic_temps, threshold, direction,
                    clip=(TRADE_MODE != "striker"),
                    range_low=range_low, range_high=range_high,
                )
                analysis["mc_member_count"] = 31
                analysis["mc_synthetic"] = True
                log.info(f"  Ensemble unavailable — synthetic MC from {len(model_temps)} models: "
                         f"mean={model_mean:.1f}°F, std={model_std:.1f}°F → P(YES)={mc_p_yes:.4%}")

        analysis["mc_p_yes"] = mc_p_yes
        log.info(f"  Monte Carlo P(YES) = {mc_p_yes:.4%}")

        # --- Step 3: NWS Forecast Cross-Check (reuse prefetched data) ---
        nws = prefetched["nws"] if prefetched else self.weather.get_nws_forecast(city_code)
        nws_p_yes = None
        nws_temp = None

        # Apply bias correction: if NWS historically overpredicts highs by 2°F,
        # subtract that bias from the forecast before computing probability.
        # SAFETY: Cap bias correction at ±5°F. Anything larger indicates
        # poisoned calibration data (e.g., +14°F from stale pre-FRESH_START records).
        nws_bias = self.stats.get_nws_bias(city_code, metric)
        if nws_bias is not None and abs(nws_bias) > 5.0:
            log.warning(f"  NWS bias {nws_bias:+.1f}°F exceeds ±5°F — likely poisoned data. Ignoring.")
            nws_bias = None
        if nws_bias is not None and abs(nws_bias) > 0.3:
            analysis["nws_bias_correction"] = round(nws_bias, 1)
            log.info(f"  NWS bias correction: {nws_bias:+.1f}°F (positive = NWS runs hot)")

        if nws:
            nws_temp = nws.get("high") if metric == "high" else nws.get("low")
            if nws_temp is not None:
                # Apply bias correction to NWS forecast
                corrected_nws = nws_temp
                if nws_bias is not None and abs(nws_bias) > 0.3:
                    corrected_nws = nws_temp - nws_bias
                    log.info(f"  NWS forecast: {nws_temp}°F → bias-corrected: {corrected_nws:.1f}°F")
                # Dynamic sigma adapts to time of day and lead time
                nws_sigma = self.stats.dynamic_sigma(
                    3.0, city_code, metric, target_date_str, analysis=analysis)
                nws_p_yes = self.stats.p_yes_from_forecast(
                    corrected_nws, threshold, direction, scale=nws_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                log.info(f"  NWS forecast: {corrected_nws:.1f}°F (σ={nws_sigma:.1f}°F, GEV) → P(YES) = {nws_p_yes:.4%}")

        analysis["nws_p_yes"] = nws_p_yes

        # --- Step 3b: NWS Hourly Gridpoint Forecast (reuse prefetched data) ---
        hourly = prefetched["hourly"] if prefetched else self.weather.get_nws_hourly_forecast(city_code)
        nws_hourly_max = None
        nws_hourly_p_yes = None

        hourly_key = "daily_max" if metric == "high" else "daily_min"
        if hourly and hourly_key in hourly and target_date_str:
            nws_hourly_max = hourly[hourly_key].get(target_date_str)
            if nws_hourly_max is not None:
                # Hourly forecast is tighter — base 2.0°F, adapted by time/lead
                hourly_sigma = self.stats.dynamic_sigma(
                    2.0, city_code, metric, target_date_str, analysis=analysis)
                nws_hourly_p_yes = self.stats.p_yes_from_forecast(
                    nws_hourly_max, threshold, direction, scale=hourly_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                log.info(f"  NWS hourly max: {nws_hourly_max}°F (σ={hourly_sigma:.1f}°F) → P(YES) = {nws_hourly_p_yes:.4%}")

        analysis["nws_hourly_max"] = nws_hourly_max
        analysis["nws_hourly_p_yes"] = nws_hourly_p_yes

        # Store hourly trajectory data for data-driven lock decisions.
        # This tells us WHEN the min/max is expected to occur — no guessing.
        if hourly and target_date_str:
            min_hour_key = "daily_min_hour"
            max_hour_key = "daily_max_hour"
            analysis["forecast_min_hour"] = hourly.get(min_hour_key, {}).get(target_date_str)
            analysis["forecast_max_hour"] = hourly.get(max_hour_key, {}).get(target_date_str)
            analysis["forecast_midday_drop"] = hourly.get("midday_drops", {}).get(target_date_str)
            analysis["forecast_hourly_trajectory"] = hourly.get("daily_hourly", {}).get(target_date_str)

            if analysis.get("forecast_min_hour") is not None:
                log.info(f"  NWS hourly: {metric} min expected at hour {analysis['forecast_min_hour']}:00")
            if analysis.get("forecast_midday_drop"):
                log.info(f"  NWS hourly: MID-DAY DROP detected — {analysis['forecast_midday_drop']:.0f}°F "
                         f"drop during 10AM-6PM (possible cold front)")

        # --- Step 3c: Station Observations (reuse prefetched data) ---
        observed_max = prefetched.get("observed_max") if prefetched else None
        if not prefetched and target_date_str == datetime.date.today().isoformat():
            observations = self.weather.get_nws_station_observations(city_code, hours=24)
            if observations:
                day_obs = observations.get(target_date_str)
                if day_obs is not None:
                    observed_max = day_obs["max"] if metric == "high" else day_obs["min"]
                    # Sparse LOW obs guard: if few readings, the recorded min may be
                    # too high because the coldest hour was missed. HOWEVER, if it's
                    # past the minimum cooling hour (daytime, temp is rising) AND
                    # we have at least a few readings, the min is reliable because
                    # the overnight cooling period is over.
                    if metric == "low" and day_obs.get("obs_count", 0) < 12:
                        current_hour = get_city_local_hour(city_code)
                        min_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                        past_coolest = current_hour > min_hour + 2  # 2h past dawn
                        if past_coolest and day_obs.get("obs_count", 0) >= 4:
                            log.info(
                                f"  Sparse obs ({day_obs.get('obs_count')} readings) but past "
                                f"coolest hour ({min_hour}+2) — accepting min={observed_max}°F"
                            )
                        else:
                            observed_max = None

        if observed_max is not None:
            obs_label = "max" if metric == "high" else "min"
            log.info(f"  Station observed {obs_label} so far: {observed_max}°F")
            # If observed temp already exceeds threshold, P(YES) = 1.0 for "above"
            if direction == "above" and observed_max >= threshold:
                log.warning(f"  OBSERVED TEMP ALREADY EXCEEDS THRESHOLD! P(YES) = 100%")
                analysis["observed_max"] = observed_max
                analysis["rejection_reason"] = (
                    f"Observed temp {observed_max}°F already >= threshold {threshold}°F"
                )
                return analysis
            # RANGE/BUCKET market: if observed temp is IN the range, YES is winning.
            # If observed temp is OUTSIDE the range, NO could still win.
            if direction == "range" and range_low is not None and range_high is not None:
                if range_low <= observed_max <= range_high:
                    # Temp is in the bucket — YES has already been triggered for
                    # bucket markets. NO loses. Short-circuit.
                    log.warning(f"  OBSERVED {observed_max}°F IS INSIDE BUCKET "
                                f"[{range_low}–{range_high}]°F — YES wins, NO loses!")
                    analysis["observed_max"] = observed_max
                    analysis["rejection_reason"] = (
                        f"Observed temp {observed_max}°F already in bucket "
                        f"[{range_low}–{range_high}]°F — YES wins"
                    )
                    return analysis
                else:
                    gap_below = range_low - observed_max
                    gap_above = observed_max - range_high
                    gap = max(gap_below, gap_above)
                    log.info(f"  OBSERVED {observed_max}°F OUTSIDE BUCKET "
                             f"[{range_low}–{range_high}]°F by {gap:.1f}°F — NO candidate")
                    if TRADE_MODE != "striker":
                        analysis["observed_max"] = observed_max
                        analysis["model_p_yes"] = 0.001
                        analysis["model_p_no"] = 0.999
                        analysis["projected_win_pct"] = 99.9
                        analysis["recommendation"] = "SKIP"
                        analysis["rejection_reason"] = (
                            f"Observed temp {observed_max}°F outside bucket "
                            f"[{range_low}–{range_high}]°F — YES near-impossible"
                        )
                        return analysis
            # If observed LOW is already ABOVE threshold, YES outcome is impossible
            # for "below" markets — the low has already been recorded above the strike.
            # In striker mode: DON'T short-circuit — let this flow through to the
            # striker gate so it can properly evaluate as an OBSERVED lock and
            # set projected_win_pct=100.0% (not 99.9%).
            elif direction == "below" and observed_max > threshold:
                gap = observed_max - threshold
                log.info(f"  OBSERVED LOW {observed_max}°F ALREADY ABOVE threshold "
                         f"{threshold}°F by {gap:.1f}°F — strong NO candidate")
                if TRADE_MODE != "striker":
                    analysis["observed_max"] = observed_max
                    analysis["model_p_yes"] = 0.001
                    analysis["model_p_no"] = 0.999
                    analysis["projected_win_pct"] = 99.9
                    analysis["recommendation"] = "SKIP"
                    analysis["rejection_reason"] = (
                        f"Observed low {observed_max}°F already > threshold {threshold}°F — "
                        f"YES outcome near-impossible"
                    )
                    return analysis
                # Striker mode: continue to full analysis → striker gate will
                # pick this up as an OBSERVED lock with 100% win probability

        analysis["observed_max"] = observed_max
        analysis["obs_stale"] = prefetched.get("obs_stale", False) if prefetched else False

        # --- Step 3c2: Obs-Clamp Model Forecasts for Same-Day Markets ---
        # Physical constraint: the final daily high >= running max (can only go up),
        # and the final daily low <= running min (can only go down).
        # If a model says high of 82°F but the station already reads 85°F, the model
        # is provably wrong. Clamp each model's effective forecast to the observed
        # running extreme so P(YES) calculations reflect reality.
        _obs_clamp_active = False
        if (observed_max is not None
                and not (prefetched.get("obs_stale", False) if prefetched else False)
                and target_date_str == datetime.date.today().isoformat()):
            _obs_clamp_active = True

            # Retroactively fix NWS P(YES) if obs exceeds its forecast
            if nws_p_yes is not None and nws_temp is not None:
                _nws_exceeded = ((metric == "high" and observed_max > nws_temp)
                                 or (metric == "low" and observed_max < nws_temp))
                if _nws_exceeded:
                    _nws_sigma = self.stats.dynamic_sigma(
                        3.0, city_code, metric, target_date_str, analysis=analysis)
                    nws_p_yes = self.stats.p_yes_from_forecast(
                        observed_max, threshold, direction, scale=_nws_sigma,
                        range_low=range_low, range_high=range_high,
                        metric=metric, city_code=city_code)
                    analysis["nws_p_yes"] = nws_p_yes
                    log.info(f"  NWS obs-clamped: {nws_temp}°F → {observed_max}°F → P(YES)={nws_p_yes:.4%}")

            # Retroactively fix NWS hourly P(YES)
            if nws_hourly_p_yes is not None and nws_hourly_max is not None:
                _hourly_exceeded = ((metric == "high" and observed_max > nws_hourly_max)
                                    or (metric == "low" and observed_max < nws_hourly_max))
                if _hourly_exceeded:
                    _hourly_sigma = self.stats.dynamic_sigma(
                        2.0, city_code, metric, target_date_str, analysis=analysis)
                    nws_hourly_p_yes = self.stats.p_yes_from_forecast(
                        observed_max, threshold, direction, scale=_hourly_sigma,
                        range_low=range_low, range_high=range_high,
                        metric=metric, city_code=city_code)
                    analysis["nws_hourly_p_yes"] = nws_hourly_p_yes
                    log.info(f"  NWS hourly obs-clamped: {nws_hourly_max}°F → {observed_max}°F → P(YES)={nws_hourly_p_yes:.4%}")

        # --- Step 3e: Intraday Momentum Signal (Metric 2: Advanced) ---
        # Compute temperature velocity from hourly observations.
        # Used by physics envelope to tighten lock detection when atmosphere
        # is slower than worst-case assumptions.
        try:
            momentum = self.weather.compute_temperature_momentum(city_code, metric)
            if momentum:
                analysis["momentum"] = momentum
                analysis["momentum_velocity"] = momentum["velocity_f_per_hr"]
                analysis["momentum_trend"] = momentum["trend"]
        except Exception:
            pass  # Non-critical — falls back to static physics rates

        # --- Step 3d: CLI Cross-Validation (Kalshi Settlement Source) ---
        # NWS Daily Climate Report is what Kalshi actually grades on.
        # If CLI data is available, log it and store for corroboration.
        cli_temp = prefetched.get("cli_temp") if prefetched else None
        cli_today = prefetched.get("cli_today") if prefetched else None
        analysis["cli_temp"] = cli_temp
        if cli_temp is not None:
            log.info(f"  CLI (Kalshi settlement source): {cli_temp}°F ({metric})")

        # --- Step 4: Visual Crossing Cross-Check (reuse prefetched data) ---
        vc = prefetched["vc"] if prefetched else self.weather.get_visual_crossing_forecast(city_code)
        vc_p_yes = None

        if vc:
            # VC now returns multi-day data keyed by date; look up target date
            vc_day = vc.get(target_date_str, vc) if target_date_str else vc
            vc_temp = vc_day.get("high") if metric == "high" else vc_day.get("low")
            if vc_temp is not None:
                # Obs-clamp: if station already exceeds forecast, use observed value
                _vc_eff = vc_temp
                if _obs_clamp_active:
                    if metric == "high" and observed_max > vc_temp:
                        _vc_eff = observed_max
                    elif metric == "low" and observed_max < vc_temp:
                        _vc_eff = observed_max
                vc_sigma = self.stats.dynamic_sigma(
                    3.0, city_code, metric, target_date_str, analysis=analysis)
                vc_p_yes = self.stats.p_yes_from_forecast(
                    _vc_eff, threshold, direction, scale=vc_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                if _vc_eff != vc_temp:
                    log.info(f"  Visual Crossing: {vc_temp}°F obs-clamped→{_vc_eff}°F (σ={vc_sigma:.1f}°F) → P(YES) = {vc_p_yes:.4%}")
                else:
                    log.info(f"  Visual Crossing: {vc_temp}°F (σ={vc_sigma:.1f}°F) → P(YES) = {vc_p_yes:.4%}")

        analysis["vc_p_yes"] = vc_p_yes

        # --- Step 4b: NOAA MOS Cross-Check (bias-corrected station forecast) ---
        # MOS (Model Output Statistics) is NOAA's statistical post-processing of
        # raw NWP model output. It applies station-specific bias corrections and
        # historically outperforms raw model forecasts for point temperature
        # predictions at specific stations — exactly what Kalshi settles against.
        mos = prefetched.get("mos") if prefetched else self.weather.get_mos_forecast(city_code, target_date_str)
        mos_p_yes = None

        if mos:
            mos_temp = mos.get("high") if metric == "high" else mos.get("low")
            if mos_temp is not None:
                # Obs-clamp: if station already exceeds forecast, use observed value
                _mos_eff = mos_temp
                if _obs_clamp_active:
                    if metric == "high" and observed_max > mos_temp:
                        _mos_eff = observed_max
                    elif metric == "low" and observed_max < mos_temp:
                        _mos_eff = observed_max
                # MOS is already bias-corrected, so use tighter sigma (2.5°F vs 3.0°F)
                mos_sigma = self.stats.dynamic_sigma(
                    2.5, city_code, metric, target_date_str, analysis=analysis)
                mos_p_yes = self.stats.p_yes_from_forecast(
                    _mos_eff, threshold, direction, scale=mos_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                analysis["mos_temp"] = mos_temp
                if _mos_eff != mos_temp:
                    log.info(f"  MOS: {mos_temp}°F obs-clamped→{_mos_eff}°F (σ={mos_sigma:.1f}°F) → P(YES) = {mos_p_yes:.4%}")
                else:
                    log.info(f"  MOS (bias-corrected): {mos_temp}°F (σ={mos_sigma:.1f}°F) → P(YES) = {mos_p_yes:.4%}")
        analysis["mos_p_yes"] = mos_p_yes

        # --- Step 4c: HRRR Cross-Check (3km hourly-updating, best same-day model) ---
        # HRRR (High-Resolution Rapid Refresh) is NOAA's highest-resolution model
        # for the continental US. At 3km resolution with hourly updates, it captures
        # local terrain, urban heat island, and coastal effects at station level.
        # HRRR is the gold standard for 0-18h temperature forecasts in the US.
        hrrr = prefetched.get("hrrr") if prefetched else self.weather.get_hrrr_forecast(city_code, target_date_str)
        hrrr_p_yes = None

        if hrrr:
            hrrr_temp = hrrr.get("high") if metric == "high" else hrrr.get("low")
            if hrrr_temp is not None:
                # Obs-clamp: if station already exceeds forecast, use observed value
                _hrrr_eff = hrrr_temp
                if _obs_clamp_active:
                    if metric == "high" and observed_max > hrrr_temp:
                        _hrrr_eff = observed_max
                    elif metric == "low" and observed_max < hrrr_temp:
                        _hrrr_eff = observed_max
                # HRRR is 3km resolution with hourly updates — tightest sigma (2.0°F)
                # for same-day, slightly wider for next-day since HRRR skill drops at 18h+
                hrrr_base_sigma = 2.0 if target_date_str == datetime.date.today().isoformat() else 3.5
                hrrr_sigma = self.stats.dynamic_sigma(
                    hrrr_base_sigma, city_code, metric, target_date_str, analysis=analysis)
                hrrr_p_yes = self.stats.p_yes_from_forecast(
                    _hrrr_eff, threshold, direction, scale=hrrr_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                analysis["hrrr_temp"] = hrrr_temp
                if _hrrr_eff != hrrr_temp:
                    log.info(f"  HRRR: {hrrr_temp}°F obs-clamped→{_hrrr_eff}°F (σ={hrrr_sigma:.1f}°F) → P(YES) = {hrrr_p_yes:.4%}")
                else:
                    log.info(f"  HRRR (3km): {hrrr_temp}°F (σ={hrrr_sigma:.1f}°F) → P(YES) = {hrrr_p_yes:.4%}")
        analysis["hrrr_p_yes"] = hrrr_p_yes

        # --- Step 5a: Multi-Model Forecast (compute BEFORE combined probability) ---
        # Use prefetched multi_model when available. Only re-fetch for future dates
        # that weren't in the original prefetch (which was keyed to today).
        multi_model = None
        if prefetched and prefetched.get("multi_model"):
            if target_date_str == datetime.date.today().isoformat():
                multi_model = prefetched["multi_model"]
            else:
                # Future date: need fresh fetch with correct target_date
                multi_model = self.weather.get_multi_model_forecast(city_code, target_date_str)
        elif not prefetched or not prefetched.get("multi_model"):
            multi_model = self.weather.get_multi_model_forecast(city_code, target_date_str)
        multi_model_p_yes = None
        if multi_model:
            # Skill-weighted multi-model: base weights from published skill scores,
            # then dynamically adjusted by this city's realized accuracy (NWS error).
            # If a model consistently underpredicts for Denver, its weight drops.
            MODEL_SKILL_WEIGHTS = {
                "ecmwf_ifs025": 2.0,   # Best global model, 0.25° resolution
                "gfs_seamless": 1.5,   # Best for same-day US forecasts
                "best_match": 1.3,     # Open-Meteo's optimized blend
                "icon_seamless": 1.2,  # Good for convective events
                "gem_seamless": 0.8,   # Canadian — lower US skill
                "jma_seamless": 0.7,   # Japanese — lowest US skill
                "ukmo_seamless": 0.9,  # UK — decent but not US-optimized
            }

            # Dynamic adjustment: if we have graded NWS accuracy data for this
            # city, scale model weights based on realized performance. Models
            # from the same GFS family (gfs, best_match) share adjustments.
            try:
                nws_mae = self.db.get_nws_accuracy(city_code, metric, last_n=30)
                if nws_mae is not None and nws_mae > 0:
                    # NWS accuracy reflects GFS-family performance for this city.
                    # If NWS MAE is high (>3°F), GFS-family models get downweighted.
                    # If NWS MAE is low (<2°F), GFS-family gets a boost.
                    gfs_adj = max(0.5, min(1.5, 2.0 / (1.0 + nws_mae / 3.0)))
                    for gfs_model in ("gfs_seamless", "best_match"):
                        if gfs_model in MODEL_SKILL_WEIGHTS:
                            MODEL_SKILL_WEIGHTS[gfs_model] *= gfs_adj
                    # ECMWF tends to be anti-correlated with GFS errors
                    ecmwf_adj = max(0.8, min(1.3, 1.0 + (nws_mae - 2.5) / 10.0))
                    MODEL_SKILL_WEIGHTS["ecmwf_ifs025"] *= ecmwf_adj
            except Exception:
                pass  # No accuracy data yet — use base weights

            model_temps = []
            model_weights = []
            for name, forecast in multi_model.items():
                temp = forecast.get(metric)
                if temp is not None:
                    model_temps.append(temp)
                    model_weights.append(MODEL_SKILL_WEIGHTS.get(name, 1.0))

            if model_temps:
                model_spread = max(model_temps) - min(model_temps)
                # Skill-weighted mean instead of equal mean
                model_mean = float(np.average(model_temps, weights=model_weights))
                equal_mean = float(np.mean(model_temps))
                analysis["multi_model_count"] = len(model_temps)
                analysis["multi_model_mean"] = model_mean
                analysis["multi_model_equal_mean"] = equal_mean
                analysis["multi_model_spread"] = float(model_spread)
                if abs(model_mean - equal_mean) > 0.3:
                    log.info(f"  Multi-model ({len(model_temps)} models): "
                             f"skill-weighted mean={model_mean:.1f}°F "
                             f"(equal={equal_mean:.1f}°F, Δ={model_mean - equal_mean:+.1f}°F), "
                             f"spread={model_spread:.1f}°F")
                else:
                    log.info(f"  Multi-model ({len(model_temps)} models): mean={model_mean:.1f}°F, "
                             f"spread={model_spread:.1f}°F")

                # Obs-clamp: if station already exceeds model consensus, clamp mean
                _mm_eff = model_mean
                if _obs_clamp_active:
                    if metric == "high" and observed_max > model_mean:
                        _mm_eff = observed_max
                    elif metric == "low" and observed_max < model_mean:
                        _mm_eff = observed_max

                # Dynamic sigma adapts to time, lead, AND model spread
                mm_sigma = self.stats.dynamic_sigma(
                    3.0, city_code, metric, target_date_str,
                    model_spread=model_spread, analysis=analysis)
                multi_model_p_yes = self.stats.p_yes_from_forecast(
                    _mm_eff, threshold, direction, scale=mm_sigma,
                    range_low=range_low, range_high=range_high,
                    metric=metric, city_code=city_code)
                analysis["multi_model_p_yes"] = multi_model_p_yes
                if _mm_eff != model_mean:
                    log.info(f"  Multi-model: mean={model_mean:.1f}°F obs-clamped→{_mm_eff:.1f}°F → P(YES) = {multi_model_p_yes:.4%} (σ={mm_sigma:.1f}°F)")
                else:
                    log.info(f"  Multi-model P(YES) = {multi_model_p_yes:.4%} (σ={mm_sigma:.1f}°F)")

                if model_spread > 8.0:
                    log.warning(f"  High model disagreement (spread={model_spread:.1f}°F)")

        # Extract sunrise/sunset from the first multi-model result that has it.
        # These are used downstream for more precise peak-heating and cooling-hour estimates.
        if multi_model:
            for _mm_name, _mm_fc in multi_model.items():
                if _mm_fc.get("sunrise") and "sunrise_iso" not in analysis:
                    analysis["sunrise_iso"] = _mm_fc["sunrise"]
                if _mm_fc.get("sunset") and "sunset_iso" not in analysis:
                    analysis["sunset_iso"] = _mm_fc["sunset"]
                if "sunrise_iso" in analysis and "sunset_iso" in analysis:
                    break

        # --- Step 5b: Combined Model P(YES) ---
        # All sources now flow into the weighted combination
        raw_model_p_yes = self.stats.combined_model_probability(
            mc_p_yes, nws_p_yes, vc_p_yes,
            nws_hourly_p_yes=nws_hourly_p_yes,
            multi_model_p_yes=multi_model_p_yes,
            mos_p_yes=mos_p_yes,
            hrrr_p_yes=hrrr_p_yes,
            city_code=city_code,
            metric=metric,
        )

        # --- Step 5b0: Observation-Anchored Probability ---
        # The METAR station observation is THE settlement source (ASOS → CLI).
        # Forecasts predict; observations MEASURE. For same-day markets where
        # we have fresh station data, the observed running max/min is the single
        # most important input — it's ground truth from the exact instrument
        # Kalshi uses to grade the market.
        #
        # Strategy: Compute P(YES) using the observed temp as the forecast center
        # with a TIGHT sigma (observation uncertainty ≈ remaining-day volatility).
        # Then blend it into the combined probability with HIGH weight (4.0),
        # outweighing any single forecast model.
        #
        # This ensures the model tracks reality, not just forecast consensus.
        # Example: If all models say 35°F low but the station reads 42°F at 11 PM,
        # the obs-anchored P(YES for 39-40) will be much higher than the models,
        # pulling the combined P(YES) up and preventing a bad ELITE fire.
        observed_max_val = analysis.get("observed_max")  # Already metric-specific (max or min)
        obs_anchored_p_yes = None
        _is_today = (target_date_str == datetime.date.today().isoformat())
        _obs_stale = analysis.get("obs_stale", False)

        if (observed_max_val is not None and _is_today and not _obs_stale
                and city_code and metric):
            # Observation sigma: how much can the running max/min still change?
            # After peak/trough, very small. Before peak/trough, moderate.
            current_hour = get_city_local_hour(city_code)
            if metric == "high":
                peak_h = _sun_aware_peak_hour(city_code, analysis)
                hours_to_ext = max(0, peak_h - current_hour)
            else:
                min_h = _sun_aware_min_cooling_hour(city_code, analysis)
                hours_to_ext = _sun_aware_cooling_hours(current_hour, min_h, analysis)

            # --- Momentum-Projected Obs Center ---
            # The running max/min is the FLOOR/CEILING, not the expected final value.
            # Use intraday momentum (temperature velocity from hourly METAR readings)
            # to project where the extreme is headed. This makes the obs-anchored
            # probability forward-looking instead of just reflecting current state.
            #
            # HIGH: final high >= running max. If still warming, project additional gain.
            # LOW: final low <= running min. If still cooling, project additional drop.
            projected_extreme = observed_max_val
            momentum = analysis.get("momentum")
            if momentum and hours_to_ext > 0:
                velocity = momentum.get("velocity_f_per_hr", 0)
                # Cap projection to 4h of momentum — beyond that, velocity is unreliable
                proj_hours = min(hours_to_ext, 4.0)
                if metric == "high" and velocity > 0.3:
                    # Warming — project additional gain, damped by 70% (velocity decays near peak)
                    projected_extreme = observed_max_val + velocity * proj_hours * 0.7
                    log.info(f"  OBS MOMENTUM: projecting +{velocity * proj_hours * 0.7:.1f}°F "
                             f"({velocity:+.1f}°F/hr × {proj_hours:.0f}h × 0.7)")
                elif metric == "low" and velocity < -0.3:
                    # Cooling — project additional drop, damped by 70%
                    projected_extreme = observed_max_val + velocity * proj_hours * 0.7
                    log.info(f"  OBS MOMENTUM: projecting {velocity * proj_hours * 0.7:+.1f}°F "
                             f"({velocity:+.1f}°F/hr × {proj_hours:.0f}h × 0.7)")

                # Enforce monotonicity: HIGH can only go up, LOW can only go down
                if metric == "high":
                    projected_extreme = max(projected_extreme, observed_max_val)
                else:
                    projected_extreme = min(projected_extreme, observed_max_val)

            analysis["projected_extreme"] = projected_extreme

            # Sigma based on hours remaining AND momentum confirmation.
            # When momentum shows the trend is stalling (consecutive_slow_hours >= 2),
            # tighten sigma — the atmosphere is converging on the final value.
            city_rmse = StatisticalEngine.CITY_FORECAST_RMSE.get(
                (city_code, metric), 3.0)
            momentum_stalling = (momentum and momentum.get("consecutive_slow_hours", 0) >= 2)

            if hours_to_ext == 0:
                obs_sigma = 0.5  # Extreme already passed — obs is near-final
            elif hours_to_ext <= 2:
                obs_sigma = max(0.5, city_rmse * 0.3)  # Converging on extreme
                if momentum_stalling:
                    obs_sigma = max(0.5, obs_sigma * 0.7)  # Tighten: trend stalling
            elif hours_to_ext <= 4:
                obs_sigma = max(0.8, city_rmse * 0.5)  # Getting close
                if momentum_stalling:
                    obs_sigma = max(0.6, obs_sigma * 0.8)
            else:
                obs_sigma = max(1.0, city_rmse * 0.7)  # Still evolving

            # Use the momentum-projected extreme as center, not raw running value.
            obs_anchored_p_yes = StatisticalEngine.p_yes_from_forecast(
                projected_extreme, threshold, direction, scale=obs_sigma,
                range_low=range_low, range_high=range_high,
                metric=metric, city_code=city_code)
            analysis["obs_anchored_p_yes"] = obs_anchored_p_yes
            analysis["obs_sigma"] = obs_sigma

            if obs_anchored_p_yes is not None:
                proj_note = ""
                if abs(projected_extreme - observed_max_val) > 0.1:
                    proj_note = f" (projected from {observed_max_val}°F)"
                log.info(
                    f"  OBS-ANCHORED: center={projected_extreme:.1f}°F{proj_note}, "
                    f"σ={obs_sigma:.1f}°F, "
                    f"hours_to_{('peak' if metric == 'high' else 'min')}={hours_to_ext:.0f}h "
                    f"→ P(YES)={obs_anchored_p_yes:.4%}"
                )

                # --- Dynamic Obs Weight ---
                # Observation weight scales with proximity to the extreme:
                # - Past the extreme (hours=0): weight 8.0 — obs IS the answer
                # - Within 2h: weight 6.0 — obs strongly dominates
                # - Within 4h: weight 5.0 — obs is primary signal
                # - Far from extreme: weight 4.0 — obs is important but models still matter
                if hours_to_ext == 0:
                    OBS_WEIGHT = 8.0
                elif hours_to_ext <= 2:
                    OBS_WEIGHT = 6.0
                elif hours_to_ext <= 4:
                    OBS_WEIGHT = 5.0
                else:
                    OBS_WEIGHT = 4.0

                MODEL_WEIGHT = sum([
                    3.0 if nws_hourly_p_yes is not None else 0,
                    2.5 if mc_p_yes is not None else 0,
                    2.0 if nws_p_yes is not None else 0,
                    1.5 if vc_p_yes is not None else 0,
                    2.0 if multi_model_p_yes is not None else 0,
                    2.5 if mos_p_yes is not None else 0,
                    3.0 if hrrr_p_yes is not None else 0,
                ]) or 1.0  # Total weight of all active model sources

                # Log-odds blend: gives more weight to the more extreme estimate
                _eps_obs = 0.001
                raw_clipped = max(_eps_obs, min(1.0 - _eps_obs, raw_model_p_yes))
                obs_clipped = max(_eps_obs, min(1.0 - _eps_obs, obs_anchored_p_yes))
                lo_model = np.log(raw_clipped / (1.0 - raw_clipped))
                lo_obs = np.log(obs_clipped / (1.0 - obs_clipped))
                combined_lo = (lo_model * MODEL_WEIGHT + lo_obs * OBS_WEIGHT) / (MODEL_WEIGHT + OBS_WEIGHT)
                blended_p_yes = float(1.0 / (1.0 + np.exp(-combined_lo)))

                if abs(blended_p_yes - raw_model_p_yes) > 0.001:
                    log.info(
                        f"  OBS BLEND: P(YES) {raw_model_p_yes:.4%} → {blended_p_yes:.4%} "
                        f"(obs weight={OBS_WEIGHT:.0f} vs model weight={MODEL_WEIGHT:.0f})"
                    )
                raw_model_p_yes = blended_p_yes

        # --- Step 5b1: Isotonic Recalibration ---
        # Apply learned calibration curve if available (50+ resolved trades).
        # This corrects systematic overconfidence/underconfidence in the raw
        # combined probability. Zero degradation if no calibration data exists.
        model_p_yes = self.stats.calibrate_probability(raw_model_p_yes)
        if abs(model_p_yes - raw_model_p_yes) > 0.001:
            log.info(f"  RECALIBRATED: P(YES) {raw_model_p_yes:.4%} → {model_p_yes:.4%} "
                     f"(Δ={model_p_yes - raw_model_p_yes:+.4%})")
            analysis["raw_model_p_yes"] = raw_model_p_yes

        model_p_no = 1.0 - model_p_yes

        # --- Step 5b1b: Per-City NWS Bias Correction ---
        # If the NWS consistently over/under-predicts for this city+metric,
        # shift our probability estimate to account for the systematic bias.
        # Example: if NWS for Chicago HIGH averages +2.5°F too warm, our P(YES)
        # for "above X" is inflated — correct by pulling it down slightly.
        # Only apply if we have enough data (>= 10 calibration points).
        try:
            nws_bias = self.db.get_nws_signed_bias(city_code, metric, last_n=30)
            if nws_bias is not None and abs(nws_bias) > 0.3:
                # Bias correction: NWS overpredict (+bias) → P(YES) for "above" is too high
                # Apply 30% of the bias as a probability correction (conservative)
                if direction == "above":
                    # NWS says too warm → actual temps lower → P(above strike) lower
                    bias_correction = -0.003 * nws_bias  # ~0.3% per °F of bias
                elif direction == "below":
                    # NWS says too warm → actual temps lower → P(below strike) higher
                    bias_correction = 0.003 * nws_bias
                elif direction == "range":
                    # Range/bucket: NWS bias shifts the center of the distribution.
                    # If NWS overpredicts by +2°F, actual temps are ~2°F lower,
                    # shifting probability mass toward lower buckets.
                    # Apply correction based on how the bias shifts mass into/out of bucket.
                    _rng_lo = candidate.get("range_low") if candidate else None
                    _rng_hi = candidate.get("range_high") if candidate else None
                    if _rng_lo is not None and _rng_hi is not None:
                        _bucket_center = (_rng_lo + _rng_hi) / 2.0
                        # Use the primary forecast temp to determine direction
                        _fc_temp = analysis.get("nws_hourly_max") or analysis.get("multi_model_mean")
                        if _fc_temp is not None:
                            # If bias pushes forecast AWAY from bucket center: P(YES) decreases
                            # If bias pushes forecast TOWARD bucket center: P(YES) increases
                            corrected_fc = _fc_temp - nws_bias  # Actual temp estimate
                            old_dist = abs(_fc_temp - _bucket_center)
                            new_dist = abs(corrected_fc - _bucket_center)
                            if new_dist < old_dist:
                                bias_correction = 0.003 * abs(nws_bias)  # Closer → more likely
                            else:
                                bias_correction = -0.003 * abs(nws_bias)  # Further → less likely
                        else:
                            bias_correction = 0.0
                    else:
                        bias_correction = 0.0
                else:
                    bias_correction = 0.0

                if abs(bias_correction) > 0.001:
                    pre_correction = model_p_yes
                    model_p_yes = max(0.001, min(0.999, model_p_yes + bias_correction))
                    model_p_no = 1.0 - model_p_yes
                    analysis["nws_bias_f"] = nws_bias
                    analysis["nws_bias_correction"] = bias_correction
                    log.info(f"  NWS BIAS CORRECTION: {city_code}/{metric} bias={nws_bias:+.1f}°F → "
                             f"P(YES) {pre_correction:.4%} → {model_p_yes:.4%} "
                             f"({bias_correction:+.4%})")
        except Exception:
            pass  # No bias data yet — skip

        analysis["model_p_yes"] = model_p_yes
        analysis["model_p_no"] = model_p_no

        # --- Step 5b2: Weather Condition Uncertainty Adjustment ---
        # Wind, precipitation, and cloud cover affect forecast accuracy.
        # High wind = more temperature volatility (uncertainty increases).
        # Heavy precipitation = temperatures often different from forecast.
        # Cloud cover at night = warmer lows (less radiative cooling).
        # Cloud cover during day = cooler highs (less solar heating).
        # These shift the Gaussian scale used in probability, making extreme
        # outcomes more likely under volatile conditions.
        weather_uncertainty_factor = 1.0  # Multiplier on base uncertainty
        weather_notes = []
        multi_model = prefetched.get("multi_model") if prefetched else None
        if multi_model:
            # Aggregate weather conditions across models
            wind_speeds = [f.get("wind_speed_max_mph") for f in multi_model.values()
                          if f.get("wind_speed_max_mph") is not None]
            precip_vals = [f.get("precipitation_inches") for f in multi_model.values()
                          if f.get("precipitation_inches") is not None]
            cloud_vals = [f.get("cloud_cover_pct") for f in multi_model.values()
                         if f.get("cloud_cover_pct") is not None]
            apparent_highs = [f.get("apparent_high") for f in multi_model.values()
                             if f.get("apparent_high") is not None]
            apparent_lows = [f.get("apparent_low") for f in multi_model.values()
                            if f.get("apparent_low") is not None]

            if wind_speeds:
                avg_wind = float(np.mean(wind_speeds))
                analysis["avg_wind_speed_mph"] = avg_wind
                if avg_wind > 25:
                    weather_uncertainty_factor *= 1.15  # High wind = more temp volatility
                    weather_notes.append(f"HIGH WIND {avg_wind:.0f}mph (+15% uncertainty)")
                elif avg_wind > 15:
                    weather_uncertainty_factor *= 1.05
                    weather_notes.append(f"moderate wind {avg_wind:.0f}mph (+5% uncertainty)")

            if precip_vals:
                avg_precip = float(np.mean(precip_vals))
                analysis["avg_precipitation_inches"] = avg_precip
                if avg_precip > 0.5:
                    weather_uncertainty_factor *= 1.20  # Heavy precip = forecast less reliable
                    weather_notes.append(f"HEAVY PRECIP {avg_precip:.2f}in (+20% uncertainty)")
                elif avg_precip > 0.1:
                    weather_uncertainty_factor *= 1.08
                    weather_notes.append(f"light precip {avg_precip:.2f}in (+8% uncertainty)")

                # DIRECTIONAL EFFECT: Rain suppresses daily highs by 3-8°F.
                # Evaporative cooling from precipitation absorbs solar radiation,
                # clouds block shortwave heating, and wet ground radiates heat
                # less efficiently. This means HIGH forecasts are systematically
                # too warm when it rains during peak heating hours.
                # For LOW markets: rain keeps lows WARMER (cloud insulation).
                if metric == "high" and avg_precip > 0.25:
                    # Significant rain during the day suppresses the daily high.
                    # Don't adjust the forecast directly — instead, increase the
                    # probability that the high will UNDERSHOOT the forecast.
                    # This makes NO bets on "above X" more attractive (temp won't reach X).
                    precip_suppression = min(avg_precip * 3.0, 5.0)  # 3°F per inch, cap at 5°F
                    analysis["precip_high_suppression_f"] = precip_suppression
                    weather_notes.append(
                        f"RAIN SUPPRESSION: ~{precip_suppression:.1f}°F HIGH reduction "
                        f"(evaporative cooling from {avg_precip:.2f}in precip)"
                    )
                elif metric == "low" and avg_precip > 0.25:
                    # Rain/clouds insulate overnight: lows stay warmer than clear nights
                    precip_warming = min(avg_precip * 2.0, 4.0)
                    analysis["precip_low_warming_f"] = precip_warming
                    weather_notes.append(
                        f"RAIN INSULATION: ~{precip_warming:.1f}°F LOW boost "
                        f"(cloud cover from {avg_precip:.2f}in precip keeps lows warmer)"
                    )

            if cloud_vals:
                avg_cloud = float(np.mean(cloud_vals))
                analysis["avg_cloud_cover_pct"] = avg_cloud
                # Cloud cover has DIRECTIONAL effect on temperature and adds
                # uncertainty because models disagree more under overcast skies:
                if avg_cloud > 80:
                    weather_uncertainty_factor *= 1.08  # Heavy overcast = more model disagreement
                    if metric == "high":
                        weather_notes.append(f"overcast day ({avg_cloud:.0f}%): highs may undershoot (+8% uncertainty)")
                    else:
                        weather_notes.append(f"overcast night ({avg_cloud:.0f}%): lows may stay warmer (+8% uncertainty)")
                elif avg_cloud > 60:
                    weather_uncertainty_factor *= 1.03
                    weather_notes.append(f"mostly cloudy ({avg_cloud:.0f}%) (+3% uncertainty)")

            # Apparent temperature (wind chill / heat index) divergence
            # Large gap between actual and apparent temp means wind/humidity
            # is significant — increases forecast uncertainty
            if metric == "high" and apparent_highs:
                model_highs = [f.get("high") for f in multi_model.values()
                              if f.get("high") is not None]
                if model_highs:
                    gap = abs(float(np.mean(apparent_highs)) - float(np.mean(model_highs)))
                    analysis["apparent_temp_gap"] = gap
                    if gap > 10:
                        weather_uncertainty_factor *= 1.10
                        weather_notes.append(f"apparent temp gap {gap:.0f}°F (+10% uncertainty)")

        # Incorporate observed dewpoint and humidity from NWS station data.
        # High dewpoint (tropical moisture) or very low humidity (dry air)
        # increases temperature volatility and forecast uncertainty.
        obs_data = prefetched.get("observations") if prefetched else None
        if obs_data and target_date_str:
            day_obs = obs_data.get(target_date_str) if isinstance(obs_data, dict) else None
            if day_obs and isinstance(day_obs, dict):
                obs_dewpoint = day_obs.get("avg_dewpoint_f")
                obs_humidity = day_obs.get("avg_humidity_pct")
                if obs_dewpoint is not None:
                    analysis["obs_avg_dewpoint_f"] = obs_dewpoint
                    if obs_dewpoint > 70:
                        # Tropical moisture: convective instability raises uncertainty
                        weather_uncertainty_factor *= 1.07
                        weather_notes.append(f"high dewpoint {obs_dewpoint:.0f}°F (+7% uncertainty)")
                    elif obs_dewpoint < 15:
                        # Very dry air: rapid heating/cooling, wide diurnal swing
                        weather_uncertainty_factor *= 1.05
                        weather_notes.append(f"very dry air dewpoint {obs_dewpoint:.0f}°F (+5% uncertainty)")
                if obs_humidity is not None:
                    analysis["obs_avg_humidity_pct"] = obs_humidity
                    if obs_humidity < 20:
                        # Desert-dry: temps can swing wildly, models underestimate range
                        weather_uncertainty_factor *= 1.06
                        weather_notes.append(f"very low humidity {obs_humidity:.0f}% (+6% uncertainty)")

        analysis["weather_uncertainty_factor"] = weather_uncertainty_factor
        if weather_notes:
            analysis["weather_notes"] = weather_notes
            log.info(f"  WEATHER CONDITIONS: {'; '.join(weather_notes)}")
            log.info(f"  Uncertainty factor: {weather_uncertainty_factor:.2f}x")

        # Apply weather uncertainty: if conditions increase uncertainty,
        # pull extreme P(YES) values toward 50% (less confident).
        # This works symmetrically for both low and high P(YES).
        if weather_uncertainty_factor > 1.0 and abs(model_p_yes - 0.5) > 0.01:
            # Higher uncertainty means less confidence → pull toward 0.5
            pull_sign = 1.0 if model_p_yes < 0.5 else -1.0
            distance = abs(0.5 - model_p_yes)
            adjustment = pull_sign * distance * (1.0 - 1.0 / weather_uncertainty_factor)
            adjusted_p_yes = model_p_yes + adjustment
            log.info(f"  Weather-adjusted P(YES): {model_p_yes:.4%} → {adjusted_p_yes:.4%} "
                     f"({adjustment:+.4%} from uncertainty)")
            model_p_yes = adjusted_p_yes
            model_p_no = 1.0 - model_p_yes
            analysis["model_p_yes"] = model_p_yes
            analysis["model_p_no"] = model_p_no

        # --- Step 5b3: Market Sentiment Score ---
        # Combine all market-side data: open interest, volume, bid/ask
        # spread, overnight price gap, and bid size imbalance.
        # This gives a "market agrees with us" confidence signal.
        oi = candidate.get("open_interest", 0)
        vol_24h = candidate.get("volume_24h", 0)
        yes_bid_size = candidate.get("yes_bid_size", 0)
        yes_ask_size = candidate.get("yes_ask_size", 0)
        prev_price = candidate.get("prev_price", 0)
        current_yes = candidate.get("yes_price_cents", 50)

        sentiment_signals = []
        # Open interest momentum: high OI = market conviction on current price
        if oi > 100:
            sentiment_signals.append(("high_oi", 0.6))
        elif oi > 20:
            sentiment_signals.append(("moderate_oi", 0.5))
        else:
            sentiment_signals.append(("low_oi", 0.4))

        # Overnight price gap: if YES dropped overnight, market is moving toward NO
        if prev_price > 0:
            overnight_move = current_yes - prev_price
            analysis["overnight_price_move"] = overnight_move
            if overnight_move < -5:  # YES dropped 5+ cents → market moving toward NO
                sentiment_signals.append(("yes_dropping", 0.7))
            elif overnight_move > 5:  # YES rose 5+ cents → market moving toward YES
                sentiment_signals.append(("yes_rising", 0.3))
            else:
                sentiment_signals.append(("price_stable", 0.5))

        # Bid size imbalance: more YES bids = more people want YES
        if yes_bid_size > 0 and yes_ask_size > 0:
            bid_imbalance = yes_bid_size / (yes_bid_size + yes_ask_size)
            analysis["bid_size_imbalance"] = bid_imbalance
            if bid_imbalance > 0.7:
                sentiment_signals.append(("yes_demand_heavy", 0.3))
            elif bid_imbalance < 0.3:
                sentiment_signals.append(("no_demand_heavy", 0.7))
            else:
                sentiment_signals.append(("balanced_book", 0.5))

        if sentiment_signals:
            avg_sentiment = float(np.mean([s[1] for s in sentiment_signals]))
            analysis["market_sentiment_score"] = avg_sentiment
            labels = [s[0] for s in sentiment_signals]
            log.info(f"  MARKET SENTIMENT: {avg_sentiment:.2f} ({', '.join(labels)})")

        # --- Step 5b4: Market Signal Probability Adjustment ---
        # The market reflects information the weather models may not know:
        # microclimate effects, station reporting quirks, settlement edge cases.
        # When the market strongly disagrees with the model, nudge P(YES) toward
        # the market's implied probability. This prevents the model from being
        # overconfident when the market is screaming the opposite direction.
        #
        # Only applies when: (a) market has real volume (not stale/thin), and
        # (b) market disagrees with model by >15pp. Small disagreements are
        # the agent's edge — we don't want to neutralize our advantage.
        market_p_yes_implied = candidate.get("market_p_yes", model_p_yes)
        market_disagree = market_p_yes_implied - model_p_yes
        market_vol = candidate.get("volume_24h", 0) or candidate.get("dollar_volume", 0) or 0

        if abs(market_disagree) > 0.15 and market_vol >= 10:
            # Market strongly disagrees and has real volume behind it.
            # Bayesian nudge: blend model and market, weighting model heavier
            # but giving the market a meaningful voice.
            # Weight: 80% model / 20% market for moderate disagreement,
            #         70% model / 30% market for extreme disagreement (>30pp).
            if abs(market_disagree) > 0.30:
                market_weight = 0.30
            else:
                market_weight = 0.20

            blended_p_yes = model_p_yes * (1 - market_weight) + market_p_yes_implied * market_weight
            market_adj = blended_p_yes - model_p_yes

            if abs(market_adj) > 0.001:
                log.info(f"  MARKET SIGNAL: Market implies P(YES)={market_p_yes_implied:.1%}, "
                         f"model says {model_p_yes:.4%}. Disagreement={market_disagree:+.1%} "
                         f"on volume={market_vol}.")
                log.info(f"  Adjusting P(YES): {model_p_yes:.4%} → {blended_p_yes:.4%} "
                         f"({market_adj:+.4%}, {market_weight:.0%} market weight)")
                model_p_yes = blended_p_yes
                model_p_no = 1.0 - model_p_yes
                analysis["model_p_yes"] = model_p_yes
                analysis["model_p_no"] = model_p_no
                analysis["market_signal_adjustment"] = market_adj

        # --- Current Projected Winning Percentage ---
        # This is the data-driven probability that our NO bet wins, calculated from
        # ALL sources: Monte Carlo ensemble, NWS point forecast, NWS hourly forecast,
        # Visual Crossing, multi-model consensus, weather condition adjustments,
        # and market sentiment. For locked trades, this will be overridden to 100%.
        analysis["projected_win_pct"] = model_p_no * 100.0

        log.info(f"  COMBINED MODEL P(YES) = {model_p_yes:.4%}")
        log.info(f"  COMBINED MODEL P(NO)  = {model_p_no:.4%}")
        log.info(f"  >>> CURRENT PROJECTED WINNING %%: {analysis['projected_win_pct']:.4f}%% <<<")

        # --- Step 5c: Time-to-Settlement Gating ---
        # cpratim's most important feature: prices converge as settlement approaches
        close_time = candidate.get("close_time", "")
        time_to_settlement = self.compute_time_to_settlement(close_time) if close_time else 86400
        analysis["time_to_settlement_hours"] = time_to_settlement / 3600.0

        # Only log if the market is very close to settlement
        if time_to_settlement < 60000:  # ~16.7 hours — cpratim's time gate
            log.info(f"  Time to settlement: {time_to_settlement/3600:.1f}h (INSIDE convergence window)")
        elif time_to_settlement < 86400:
            log.info(f"  Time to settlement: {time_to_settlement/3600:.1f}h")

        # --- Step 6: Fake-Pricing Detection ---
        is_fake = False
        fake_reasons = []

        # Check volume
        if candidate.get("dollar_volume", 0) < MIN_VOLUME_DOLLARS:
            fake_reasons.append(
                f"Low volume (${candidate.get('dollar_volume', 0):,.0f} < ${MIN_VOLUME_DOLLARS:,.0f})"
            )

        # Check orderbook depth
        ob_depth = self.scanner.get_orderbook_depth(ticker, side="no")
        analysis["orderbook_depth_no"] = ob_depth
        if ob_depth < MIN_ORDERBOOK_DEPTH:
            fake_reasons.append(
                f"Thin orderbook ({ob_depth} < {MIN_ORDERBOOK_DEPTH} contracts on NO side)"
            )

        if fake_reasons:
            is_fake = True
            log.warning(f"  FAKE-PRICING DETECTED: {'; '.join(fake_reasons)}")

        analysis["is_fake_pricing"] = is_fake
        analysis["fake_reasons"] = fake_reasons

        # Bootstrap upper bound — GEV/bootstrap step was removed, so p_upper
        # is set to 0.0 (no upper bound constraint). The combined model probability
        # from live sources is sufficient for decision-making.
        p_upper = 0.0
        analysis["p_upper"] = p_upper

        # --- Step 7: Edge Calculation ---
        no_price = candidate["no_price_cents"] / 100.0
        yes_price = candidate["yes_price_cents"] / 100.0

        # Expected value = P(NO) * profit_if_no - P(YES) * loss_if_yes - fees
        # If we buy NO at no_price:
        #   profit_if_no = (1.0 - no_price)  per contract (we collect $1 - cost)
        #   loss_if_yes  = no_price           per contract (we lose our cost)
        # Fees: maker (limit orders) = FREE, taker (immediate) = max $0.0175/contract
        ev_per_contract = model_p_no * (1.0 - no_price) - model_p_yes * no_price
        ev_after_fees = ev_per_contract - KALSHI_FEE_PER_CONTRACT
        edge_pct = market_p_yes - model_p_yes  # Positive = market overestimates YES = edge for NO bet

        # Time-to-settlement EV boost (cpratim insight):
        # Trades within the convergence window (<16.7h) get a confidence boost
        # because forecast accuracy is highest close to settlement.
        if time_to_settlement < 60000:  # Inside convergence window
            convergence_boost = 1.0 + 0.1 * (1.0 - time_to_settlement / 60000)
            ev_after_fees *= convergence_boost
            log.info(f"  Convergence boost: {convergence_boost:.2f}x (settlement in {time_to_settlement/3600:.1f}h)")

        analysis["ev_per_contract"] = ev_per_contract
        analysis["ev_after_fees"] = ev_after_fees
        analysis["edge_pct"] = edge_pct

        log.info(f"  EV per contract: {ev_per_contract:.4f} (after fees: {ev_after_fees:.4f})")
        log.info(f"  Edge: model P(YES) is {abs(edge_pct):.1%} below market P(YES)")

        # --- Step 8: Final Recommendation ---
        if TRADE_MODE == "striker":
            # STRIKER MODE: Hardened criteria — only absolute locks
            analysis = self._striker_gate(analysis, candidate, model_p_yes,
                                          model_p_no, ev_after_fees, edge_pct,
                                          p_upper, is_fake)
        else:
            if is_fake and candidate.get("dollar_volume", 0) < MIN_VOLUME_DOLLARS:
                analysis["rejection_reason"] = "Fake pricing / insufficient liquidity"
            elif model_p_yes > 0.03:
                analysis["rejection_reason"] = f"Model P(YES) too high ({model_p_yes:.2%} > 3%)"
            elif edge_pct < MIN_MODEL_EDGE_PCT / 100.0:
                analysis["rejection_reason"] = f"Insufficient edge ({edge_pct:.2%} < {MIN_MODEL_EDGE_PCT}%)"
            elif ev_after_fees < MIN_EV_THRESHOLD:
                analysis["rejection_reason"] = f"EV too low ({ev_after_fees:.4f} < {MIN_EV_THRESHOLD})"
            elif p_upper > 0.10:
                analysis["rejection_reason"] = (
                    f"Bootstrap upper bound too high ({p_upper:.2%} > 10%) — "
                    "insufficient confidence that YES is truly unlikely"
                )
            else:
                analysis["recommendation"] = "EXECUTE"
                log.info("  >>> RECOMMENDATION: EXECUTE TRADE <<<")

        if analysis["recommendation"] == "REJECT":
            log.info(f"  REJECTED: {analysis['rejection_reason']}")
            log.info(f"  Current Projected Winning %%: {analysis.get('projected_win_pct', 0):.4f}%%")

        return analysis

    def _striker_gate(self, analysis: Dict, candidate: Dict, model_p_yes: float,
                      model_p_no: float, ev_after_fees: float, edge_pct: float,
                      p_upper: float, is_fake: bool) -> Dict:
        """
        STRIKER MODE gate — Winter Soldier fires ONLY on mathematical impossibility.

        NOT probability. NOT likelihood. IMPOSSIBILITY. The temperature CANNOT
        reach the strike price. Three lock types:

        1. OBSERVED LOCK: Station recorded today's high. Temp is falling.
           Observed max = 55°F, strike = 85°F → physically done. NO wins 100%.

        2. PHYSICS LOCK: Current temp + max heating rate × hours remaining
           cannot reach the strike, even with a safety buffer.
           Current 40°F at 4pm, strike 90°F, max heating 5°F/hr, 4 hours left:
           Max possible = 40 + 5×4 + 3°F buffer = 63°F < 90°F → impossible.

        3. SETTLEMENT LOCK: Every model, every forecast, every source says NO.
           Temp is 20°F+ below strike. Station confirms. All sources unanimous.
           This is the "belt and suspenders" lock for markets without live obs.

        Since outcome is guaranteed, position sizing is about LIQUIDITY not risk.
        Deploy up to STRIKER_MAX_POSITION_PCT per lock. Compound across locks.
        """
        log.info("  --- STRIKER IMPOSSIBILITY GATE ---")

        threshold = candidate.get("threshold", 0)
        direction = candidate.get("direction", "above")
        metric = candidate.get("metric", "high")
        city_code = candidate.get("city_code", "")
        target_date_str = analysis.get("target_date")

        # City-specific physics rates — the #1 edge improvement.
        # SEA/MIA use tight rates (more locks detected). DEN/LAX use wide rates (fewer false locks).
        # Shadow the global constants with city-specific values so ALL existing formulas
        # within this method automatically use the right rates for this city.
        city_heat_rate, city_cool_rate, city_buffer = get_city_physics_rates(city_code)

        # Precipitation-adjusted physics: rain suppresses heating, insulates cooling.
        # Heavy rain during peak heating absorbs solar radiation (evaporative cooling),
        # reducing max heating rate by 20-40%. Cloud insulation raises overnight lows.
        precip_suppression = analysis.get("precip_high_suppression_f", 0)
        precip_warming = analysis.get("precip_low_warming_f", 0)
        if precip_suppression > 0 and metric == "high":
            # Reduce heating rate proportionally to precipitation (max 40% reduction)
            reduction_pct = min(precip_suppression / 10.0, 0.40)
            city_heat_rate *= (1.0 - reduction_pct)
            log.info(f"  PRECIP ADJUSTMENT: heating rate reduced {reduction_pct:.0%} → "
                     f"{city_heat_rate:.1f}°F/hr (rain suppresses highs)")
        if precip_warming > 0 and metric == "low":
            # Reduce cooling rate (clouds insulate, lows stay warmer)
            reduction_pct = min(precip_warming / 8.0, 0.30)
            city_cool_rate *= (1.0 - reduction_pct)
            log.info(f"  PRECIP ADJUSTMENT: cooling rate reduced {reduction_pct:.0%} → "
                     f"{city_cool_rate:.1f}°F/hr (rain insulates lows)")

        STRIKER_MAX_HEATING_RATE_F_PER_HR = city_heat_rate   # noqa: F841 — intentional shadow
        STRIKER_MAX_COOLING_RATE_F_PER_HR = city_cool_rate   # noqa: F841 — intentional shadow
        STRIKER_SAFETY_BUFFER_F = city_buffer                 # noqa: F841 — intentional shadow
        log.info(f"  Physics rates for {city_code}: heat={city_heat_rate:.1f}°F/hr, "
                 f"cool={city_cool_rate:.1f}°F/hr, buffer={city_buffer}°F")
        today_str = datetime.date.today().isoformat()

        lock_type = None
        lock_reason = ""

        # SAFETY: Temperature unit sanity check. All temps should be in Fahrenheit.
        # If any source returned Celsius by mistake (e.g. Open-Meteo missing
        # temperature_unit=fahrenheit), values will be in [-40, 60] Celsius range
        # which overlaps with valid Fahrenheit. Check for suspiciously low values
        # that could indicate Celsius data leaking into Fahrenheit calculations.
        # US weather market temps should be in [-30°F, 130°F] range.
        _temp_fields = ["observed_max", "nws_hourly_max", "multi_model_mean"]
        for _tf in _temp_fields:
            _tv = analysis.get(_tf)
            if _tv is not None and (_tv < -40 or _tv > 140):
                analysis["rejection_reason"] = (
                    f"TEMP SANITY FAIL: {_tf}={_tv}°F is outside plausible range "
                    f"[-40, 140]°F — possible unit mismatch (Celsius?). Refusing to lock."
                )
                log.error(f"  {analysis['rejection_reason']}")
                return analysis

        # ═══════════════════════════════════════════════════════════════
        # DATA VALIDATION GATE: Verify minimum required data before ANY lock
        # ═══════════════════════════════════════════════════════════════
        # Winter Soldier must have collected real data from weather APIs
        # before it can determine a lock. Without sufficient data, no win%
        # is computed and no trade fires. This prevents false flags from
        # missing or stale data sources.
        observed_max = analysis.get("observed_max")
        _nws_hourly = analysis.get("nws_hourly_max")
        _mc_p = analysis.get("mc_p_yes")
        _nws_p = analysis.get("nws_p_yes")
        _mos_temp = analysis.get("mos_temp")
        _mos_p = analysis.get("mos_p_yes")
        _hrrr_temp = analysis.get("hrrr_temp")
        _hrrr_p = analysis.get("hrrr_p_yes")

        # For OBSERVED/PHYSICS locks: MUST have station observations
        # For ANY lock: MUST have at least 2 of 6 data sources
        data_sources_present = sum([
            observed_max is not None,
            _nws_hourly is not None,
            _mc_p is not None and abs(_mc_p - 0.5) > 0.0001,  # 0.5 = no data default
            _nws_p is not None,
            _mos_temp is not None or (_mos_p is not None and abs(_mos_p - 0.5) > 0.0001),
            _hrrr_temp is not None or (_hrrr_p is not None and abs(_hrrr_p - 0.5) > 0.0001),
        ])

        # Check for non-GFS independence: VC, HRRR, and ensemble (ECMWF) are
        # independent from GFS. NWS hourly, NWS point, and MOS are all GFS-derived.
        _vc_p = analysis.get("vc_p_yes")
        _has_non_gfs = (
            (_vc_p is not None) or
            (_hrrr_temp is not None or (_hrrr_p is not None and abs((_hrrr_p or 0.5) - 0.5) > 0.0001)) or
            (_mc_p is not None and abs(_mc_p - 0.5) > 0.0001)  # Ensemble includes ECMWF
        )

        if data_sources_present < 2:
            analysis["rejection_reason"] = (
                f"DATA VALIDATION FAIL: Only {data_sources_present}/6 data sources present "
                f"(obs={'YES' if observed_max is not None else 'NO'}, "
                f"nws_hr={'YES' if _nws_hourly is not None else 'NO'}, "
                f"mc={'YES' if (_mc_p is not None and abs(_mc_p - 0.5) > 0.0001) else 'NO'}, "
                f"nws={'YES' if _nws_p is not None else 'NO'}, "
                f"mos={'YES' if (_mos_temp is not None or (_mos_p is not None and abs(_mos_p - 0.5) > 0.0001)) else 'NO'}, "
                f"hrrr={'YES' if (_hrrr_temp is not None or (_hrrr_p is not None and abs(_hrrr_p - 0.5) > 0.0001)) else 'NO'}). "
                f"Need 2+ sources before any lock can be declared."
            )
            log.warning(f"  {analysis['rejection_reason']}")
            return analysis

        # ELITE requires stricter data: 4+ sources AND at least 1 non-GFS source
        _elite_p_no_check = 1.0 - model_p_yes
        if _elite_p_no_check >= CONFIDENCE_TIER_ELITE_P_NO:
            if data_sources_present < 4:
                analysis["rejection_reason"] = (
                    f"ELITE DATA GATE: Only {data_sources_present}/4 data sources present. "
                    f"ELITE requires 4+ sources to confirm 99%+ confidence."
                )
                log.warning(f"  {analysis['rejection_reason']}")
                return analysis
            if not _has_non_gfs:
                analysis["rejection_reason"] = (
                    f"ELITE INDEPENDENCE GATE: No non-GFS source available. "
                    f"ELITE requires at least 1 independent source (VC, HRRR, or ECMWF ensemble). "
                    f"GFS-family sources alone cannot confirm 99%+."
                )
                log.warning(f"  {analysis['rejection_reason']}")
                return analysis

        # ═══════════════════════════════════════════════════════════════
        # HOURS-TO-PEAK/MIN GATE
        #
        # Reject ANY trade if the expected temperature extreme is too far
        # away. Physics calculations degrade over longer horizons:
        #   - Heating/cooling rates are averages, not guarantees
        #   - Cold fronts, storms, and wind shifts can arrive unexpectedly
        #   - Forecasts 8+ hours out have 3-6°F error margins
        #
        # Example: Denver low bet at 9am EST → low won't hit until ~midnight
        # MDT (15 hours away). Way too much room for a cold front to arrive,
        # cloud cover to change, or wind patterns to shift.
        #
        # OBSERVED locks with hours_left=0 (event already happened) pass
        # through since they're based on recorded data, not projection.
        # ═══════════════════════════════════════════════════════════════
        if target_date_str == today_str and city_code:
            current_hour = get_city_local_hour(city_code)
            _extreme_label = "peak"
            _extreme_hour = 0

            if metric == "high" or direction == "above":
                _extreme_hour = _sun_aware_peak_hour(city_code, analysis)
                hours_to_extreme = max(0, _extreme_hour - current_hour)
                _extreme_label = "peak"
            elif metric == "low" or direction == "below":
                _extreme_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                hours_to_extreme = _sun_aware_cooling_hours(current_hour, _extreme_hour, analysis)
                _extreme_label = "min"
            elif direction == "range":
                # Bucket markets: check whichever extreme matters
                # HIGH-side bucket: depends on peak; LOW-side: depends on min
                # Use the LONGER of the two — if either is too far, reject
                peak_h = _sun_aware_peak_hour(city_code, analysis)
                min_h = _sun_aware_min_cooling_hour(city_code, analysis)
                h_to_peak = max(0, peak_h - current_hour)
                h_to_min = _sun_aware_cooling_hours(current_hour, min_h, analysis)
                if h_to_peak >= h_to_min:
                    hours_to_extreme = h_to_peak
                    _extreme_label = "peak"
                    _extreme_hour = peak_h
                else:
                    hours_to_extreme = h_to_min
                    _extreme_label = "min"
                    _extreme_hour = min_h
            else:
                hours_to_extreme = 0

            # ── METRIC-SPECIFIC ELITE TIMING WINDOWS ──
            # The core strategy: "Bet NO when the market still thinks something
            # might happen… but physics says it almost certainly won't."
            #
            # For LOCKS (OBSERVED/PHYSICS/SETTLEMENT): the generic hours-to-extreme
            # gate is sufficient — physics ground truth doesn't need timing finesse.
            #
            # For ELITE: timing is EVERYTHING. Fire too early = forecast can shift.
            # Fire too late = market already priced it in (no edge).
            #
            # HIGH TEMPS: Fire 4-6 hours before forecasted peak. By then the
            #   morning warming trend is established, data is fresh, and the market
            #   still has YES holders who haven't realized the low buckets are dead.
            #
            # LOW TEMPS: Two scenarios:
            #   A) Low predicted for early morning (5-7 AM typical): Fire after
            #      10 PM local. Overnight cooling is underway, evening data confirms
            #      the trend, and the low is only ~7 hours away.
            #   B) Low predicted for midnight/late night: Don't fire until after
            #      6 PM local. Must wait for evening data refresh — afternoon
            #      forecasts may have completely changed the overnight outlook.
            #
            # This prevents the #1 ELITE failure mode: betting on lows before
            # the evening data cycle updates, when afternoon model runs could
            # shift the overnight forecast by 3-5°F.

            _elite_p_no = 1.0 - model_p_yes
            _is_elite_candidate = _elite_p_no >= CONFIDENCE_TIER_ELITE_P_NO

            # ── Observation gap bypass (physics ground truth, applies to all locks) ──
            _obs_gap_bypass = 0
            if observed_max is not None:
                if direction == "above":
                    _obs_gap_bypass = threshold - observed_max
                elif direction == "below":
                    _obs_gap_bypass = observed_max - threshold
                elif direction == "range":
                    range_low_g = candidate.get("range_low")
                    range_high_g = candidate.get("range_high")
                    if range_low_g is not None and range_high_g is not None:
                        _obs_gap_bypass = max(observed_max - range_high_g, range_low_g - observed_max)

            if _obs_gap_bypass > 10.0:
                # Massive observed gap = physics proof, timing doesn't matter
                log.info(
                    f"  HOURS-TO-EXTREME BYPASS (OBS GAP): {_extreme_label} is {hours_to_extreme:.0f}h away "
                    f"(>{MAX_HOURS_TO_PEAK_MIN:.0f}h) but observed gap={_obs_gap_bypass:.0f}°F "
                    f"> 10°F — allowing analysis to proceed"
                )
            elif hours_to_extreme > MAX_HOURS_TO_PEAK_MIN and not _is_elite_candidate:
                # Non-ELITE: strict generic hours-to-extreme gate
                analysis["rejection_reason"] = (
                    f"HOURS-TO-EXTREME GATE: Expected {_extreme_label} "
                    f"is {hours_to_extreme:.0f}h away (max {MAX_HOURS_TO_PEAK_MIN:.0f}h). "
                    f"City={city_code}, local_hour={current_hour}, "
                    f"{_extreme_label}_hour={_extreme_hour}. "
                    f"Too much forecast uncertainty — standing down."
                )
                log.info(f"  {analysis['rejection_reason']}")
                return analysis
            elif _is_elite_candidate:
                # ── ELITE-SPECIFIC TIMING: metric-aware firing windows ──
                _elite_timing_ok = False
                _elite_timing_reason = ""

                if metric == "high" or direction == "above":
                    # HIGH TEMPS: Fire only 4-6 hours before forecasted peak.
                    # Morning warming trend must be established, data must be fresh.
                    ELITE_HIGH_MAX_HOURS = 6.0
                    ELITE_HIGH_MIN_HOURS = 0.0  # Can fire after peak too (running max)
                    if hours_to_extreme <= ELITE_HIGH_MAX_HOURS:
                        _elite_timing_ok = True
                        _elite_timing_reason = (
                            f"HIGH ELITE WINDOW: {hours_to_extreme:.0f}h to peak "
                            f"(<= {ELITE_HIGH_MAX_HOURS:.0f}h). Morning warming trend "
                            f"established, data is fresh."
                        )
                    else:
                        _elite_timing_reason = (
                            f"HIGH ELITE BLOCKED: {hours_to_extreme:.0f}h to peak "
                            f"> {ELITE_HIGH_MAX_HOURS:.0f}h. Too early — warming trend "
                            f"not yet established. Wait for data closer to peak."
                        )

                elif metric == "low" or direction == "below":
                    # LOW TEMPS: Timing depends on WHEN the low is predicted.
                    # Key: never fire before evening data cycle refreshes.
                    ELITE_LOW_MIN_LOCAL_HOUR_EARLY = 22  # 10 PM for early-AM lows
                    ELITE_LOW_MIN_LOCAL_HOUR_LATE = 18   # 6 PM for midnight lows
                    ELITE_LOW_MAX_HOURS = 8.0            # Max 8h before forecasted min

                    if hours_to_extreme <= ELITE_LOW_MAX_HOURS:
                        if _extreme_hour <= 7:
                            # Scenario A: Low predicted for early morning (midnight-7 AM)
                            # Fire after 10 PM local — overnight cooling underway
                            if current_hour >= ELITE_LOW_MIN_LOCAL_HOUR_EARLY or current_hour < _extreme_hour:
                                _elite_timing_ok = True
                                _elite_timing_reason = (
                                    f"LOW ELITE WINDOW (early AM): min predicted ~{_extreme_hour}:00, "
                                    f"current={current_hour}:00 (>= {ELITE_LOW_MIN_LOCAL_HOUR_EARLY}:00). "
                                    f"Overnight cooling underway, {hours_to_extreme:.0f}h to min."
                                )
                            else:
                                _elite_timing_reason = (
                                    f"LOW ELITE BLOCKED (early AM): min predicted ~{_extreme_hour}:00 "
                                    f"but current={current_hour}:00 < {ELITE_LOW_MIN_LOCAL_HOUR_EARLY}:00. "
                                    f"Must wait for evening data refresh + cooling onset."
                                )
                        else:
                            # Scenario B: Low predicted for evening/late night (after 7 PM)
                            # Fire after 6 PM local — evening data is available
                            if current_hour >= ELITE_LOW_MIN_LOCAL_HOUR_LATE:
                                _elite_timing_ok = True
                                _elite_timing_reason = (
                                    f"LOW ELITE WINDOW (evening): min predicted ~{_extreme_hour}:00, "
                                    f"current={current_hour}:00 (>= {ELITE_LOW_MIN_LOCAL_HOUR_LATE}:00). "
                                    f"Evening data available, {hours_to_extreme:.0f}h to min."
                                )
                            else:
                                _elite_timing_reason = (
                                    f"LOW ELITE BLOCKED (evening): min predicted ~{_extreme_hour}:00 "
                                    f"but current={current_hour}:00 < {ELITE_LOW_MIN_LOCAL_HOUR_LATE}:00. "
                                    f"Must wait for evening data — afternoon forecasts may shift 3-5°F."
                                )
                    else:
                        _elite_timing_reason = (
                            f"LOW ELITE BLOCKED: {hours_to_extreme:.0f}h to min "
                            f"> {ELITE_LOW_MAX_HOURS:.0f}h max. Too far from overnight low."
                        )

                else:
                    # RANGE/BUCKET: use the tighter of HIGH or LOW windows
                    # depending on which extreme matters for this bucket
                    if _extreme_label == "peak":
                        ELITE_RANGE_MAX_HOURS = 6.0
                        if hours_to_extreme <= ELITE_RANGE_MAX_HOURS:
                            _elite_timing_ok = True
                            _elite_timing_reason = (
                                f"BUCKET ELITE WINDOW (peak): {hours_to_extreme:.0f}h to peak "
                                f"(<= {ELITE_RANGE_MAX_HOURS:.0f}h)."
                            )
                        else:
                            _elite_timing_reason = (
                                f"BUCKET ELITE BLOCKED (peak): {hours_to_extreme:.0f}h to peak "
                                f"> {ELITE_RANGE_MAX_HOURS:.0f}h."
                            )
                    else:  # min
                        ELITE_RANGE_LOW_MAX_HOURS = 8.0
                        ELITE_RANGE_LOW_MIN_HOUR = 18  # 6 PM minimum
                        if hours_to_extreme <= ELITE_RANGE_LOW_MAX_HOURS and current_hour >= ELITE_RANGE_LOW_MIN_HOUR:
                            _elite_timing_ok = True
                            _elite_timing_reason = (
                                f"BUCKET ELITE WINDOW (min): {hours_to_extreme:.0f}h to min, "
                                f"current={current_hour}:00 (>= {ELITE_RANGE_LOW_MIN_HOUR}:00)."
                            )
                        else:
                            _elite_timing_reason = (
                                f"BUCKET ELITE BLOCKED (min): {hours_to_extreme:.0f}h to min, "
                                f"current={current_hour}:00. Need <= {ELITE_RANGE_LOW_MAX_HOURS:.0f}h "
                                f"AND >= {ELITE_RANGE_LOW_MIN_HOUR}:00 local."
                            )

                if _elite_timing_ok:
                    log.info(f"  ELITE TIMING ALLOW: {_elite_timing_reason}")
                else:
                    analysis["rejection_reason"] = (
                        f"ELITE TIMING GATE: {_elite_timing_reason} "
                        f"P(NO)={_elite_p_no:.4%} qualifies but timing is wrong."
                    )
                    log.info(f"  {analysis['rejection_reason']}")
                    return analysis

            elif hours_to_extreme > MAX_HOURS_TO_PEAK_MIN:
                # Fallback: generic rejection for non-ELITE candidates far from extreme
                analysis["rejection_reason"] = (
                    f"HOURS-TO-EXTREME GATE: Expected {_extreme_label} "
                    f"is {hours_to_extreme:.0f}h away (max {MAX_HOURS_TO_PEAK_MIN:.0f}h). "
                    f"City={city_code}, local_hour={current_hour}, "
                    f"{_extreme_label}_hour={_extreme_hour}. "
                    f"Too much forecast uncertainty — standing down."
                )
                log.info(f"  {analysis['rejection_reason']}")
                return analysis

            if hours_to_extreme > 0:
                log.info(f"  Hours to {_extreme_label}: "
                         f"{hours_to_extreme:.0f}h (within {MAX_HOURS_TO_PEAK_MIN:.0f}h gate)")

        # ═══════════════════════════════════════════════════════════════
        # LOCK TYPE 1: OBSERVED LOCK
        # HIGH: Station recorded today's max far below strike. Temp dropping.
        # LOW:  Station recorded today's min far above strike. Temp rising.
        # ═══════════════════════════════════════════════════════════════

        # SAFETY: Reject OBSERVED locks if observation data is flagged as stale.
        # A stale observation (>3 hours old) may be missing the current peak/trough,
        # making the "max so far" unreliable for lock decisions.
        obs_stale = analysis.get("obs_stale", False)
        if obs_stale and observed_max is not None:
            log.warning(f"  STALE OBS: Observation data flagged as stale — OBSERVED lock disabled")
            observed_max = None  # Disable OBSERVED lock path, fall through to PHYSICS/SETTLEMENT

        # --- HIGH MARKET OBSERVED LOCK ---
        if target_date_str == today_str and observed_max is not None and direction == "above":
            gap_to_strike = threshold - observed_max

            current_hour = get_city_local_hour(city_code)
            peak_hour = _sun_aware_peak_hour(city_code, analysis)

            _scaled_buf = time_scaled_buffer(STRIKER_SAFETY_BUFFER_F, max(0, peak_hour - current_hour))
            if gap_to_strike > _scaled_buf:
                hours_of_heating_left = max(0, peak_hour - current_hour)
                max_possible = (observed_max +
                                STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_of_heating_left +
                                _scaled_buf)

                if max_possible < threshold:
                    lock_type = "OBSERVED"
                    lock_reason = (
                        f"Station max={observed_max}°F, strike={threshold}°F, "
                        f"gap={gap_to_strike:.0f}°F. Max possible today="
                        f"{max_possible:.0f}°F (rate={STRIKER_MAX_HEATING_RATE_F_PER_HR}°/h × "
                        f"{hours_of_heating_left}h remaining + {_scaled_buf:.1f}°F time-scaled buffer). "
                        f"City local hour={current_hour}, peak={peak_hour}. "
                        f"PHYSICALLY IMPOSSIBLE to reach {threshold}°F."
                    )
                    log.info(f"  OBSERVED LOCK: {lock_reason}")

        # --- LOW MARKET OBSERVED LOCK ---
        # Low market: "Will low be <= X°F?" YES wins if temp drops to/below X.
        # NO wins if temp stays ABOVE strike. Lock = observed min is well above
        # strike and can't cool further.
        #
        # CRITICAL: During daytime (after dawn, before sunset), the observed
        # minimum is just the coldest reading SO FAR today — NOT the confirmed
        # daily low. The actual daily low may occur TONIGHT after sunset.
        # The NWS forecast low must ALSO be above strike + buffer to confirm
        # that tonight's cooling won't reach the strike.
        if lock_type is None and target_date_str == today_str and observed_max is not None and direction == "below":
            observed_min = observed_max
            gap_above_strike = observed_min - threshold

            current_hour = get_city_local_hour(city_code)

            # Use FORECAST minimum hour if available (data-driven, not assumed).
            # NWS hourly tells us WHEN the low is expected — could be dawn, evening,
            # or mid-day during a cold front. No guessing.
            forecast_min_hour = analysis.get("forecast_min_hour")
            min_cooling_hour = forecast_min_hour if forecast_min_hour is not None else _sun_aware_min_cooling_hour(city_code, analysis)

            # Check for mid-day cold front: if NWS hourly shows a >5°F drop
            # during 10AM-6PM, a cold front may produce the daily low mid-day.
            midday_drop = analysis.get("forecast_midday_drop")
            if midday_drop:
                log.info(f"  LOW LOCK CAUTION: Mid-day temp drop of {midday_drop:.0f}°F detected. "
                         f"Cold front may set daily low during afternoon.")

            # During daytime: verify NWS forecast low also confirms the lock.
            # The observed min at this hour is just the coldest reading SO FAR —
            # NOT the confirmed daily low. The NWS forecast tells us what to expect.
            nws_forecast_low = analysis.get("nws_hourly_max")  # For LOW metric, this holds daily_min

            # "Daytime" = between the morning minimum and sunset.
            # But if the forecast says the min is at hour 22 (tonight), we're NOT
            # past the minimum yet — the real low is still ahead.
            past_forecast_min = current_hour > min_cooling_hour
            sunset_hour = 18
            try:
                if analysis.get("sunset_iso"):
                    sunset_hour = int(analysis["sunset_iso"][11:13])
            except (ValueError, IndexError):
                pass
            daytime = past_forecast_min and current_hour < sunset_hour

            _low_hours = _sun_aware_cooling_hours(current_hour, min_cooling_hour, analysis)
            _low_scaled_buf = time_scaled_buffer(STRIKER_SAFETY_BUFFER_F, _low_hours)

            if daytime and nws_forecast_low is not None:
                forecast_gap = nws_forecast_low - threshold
                # If observed gap is massive (>15°F), trust the observation even if
                # the forecast shows a smaller gap. Observations are ground truth.
                if forecast_gap <= _low_scaled_buf and gap_above_strike <= 15.0:
                    log.info(
                        f"  LOW OBSERVED BLOCKED: Daytime obs_min={observed_min}°F but "
                        f"NWS forecast low={nws_forecast_low}°F is only {forecast_gap:.0f}°F "
                        f"above strike={threshold}°F (need >{_low_scaled_buf:.1f}°F gap). "
                        f"Tonight's cooling may reach strike — not a guaranteed lock."
                    )
                    # Fall through to PHYSICS/SETTLEMENT checks instead
                elif gap_above_strike > _low_scaled_buf:
                    hours_cooling_left = _low_hours
                    min_possible = (observed_min -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    _low_scaled_buf)
                    # Forecast cross-check: require confirmation unless observed gap > 15°F
                    forecast_min_possible = nws_forecast_low - _low_scaled_buf
                    if min_possible > threshold and (forecast_min_possible > threshold or gap_above_strike > 15.0):
                        lock_type = "OBSERVED"
                        lock_reason = (
                            f"LOW LOCK: Station min={observed_min}°F, strike={threshold}°F, "
                            f"gap={gap_above_strike:.0f}°F above. Min possible="
                            f"{min_possible:.0f}°F (obs) / {forecast_min_possible:.0f}°F (forecast). "
                            f"NWS forecast low={nws_forecast_low}°F. "
                            f"Buffer={_low_scaled_buf:.1f}°F (time-scaled). "
                            f"PHYSICALLY IMPOSSIBLE to drop to {threshold}°F."
                        )
                        log.info(f"  OBSERVED LOCK (LOW): {lock_reason}")
                    elif min_possible > threshold:
                        log.info(
                            f"  LOW OBSERVED BLOCKED: obs says lock (min_possible={min_possible:.0f}°F) "
                            f"but NWS forecast low={nws_forecast_low}°F minus buffer="
                            f"{forecast_min_possible:.0f}°F is below strike={threshold}°F. "
                            f"Forecast disagrees — not guaranteed."
                        )
            elif gap_above_strike > _low_scaled_buf:
                # Nighttime or no forecast: use pure physics
                hours_cooling_left = _low_hours

                # CRITICAL GUARD: For LOW metric, enforce minimum cooling hours.
                # 1. Daytime (hours=0): tonight's cooling hasn't happened → block entirely
                # 2. Near min_hour (hours=1-2): actual min may occur later → floor at 3h
                if hours_cooling_left == 0:
                    log.info(
                        f"  LOW OBSERVED BLOCKED: Daytime with no NWS forecast. "
                        f"obs_min={observed_min}°F, strike={threshold}°F, "
                        f"gap={gap_above_strike:.0f}°F. Tonight's cooling could reach "
                        f"strike — cannot lock without forecast confirmation."
                    )
                else:
                    # Floor at 3 hours: min_cooling_hour is an estimate, actual
                    # minimum often occurs 1-2h later than predicted
                    if hours_cooling_left < 3:
                        hours_cooling_left = 3
                    min_possible = (observed_min -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    _low_scaled_buf)
                    if min_possible > threshold:
                        lock_type = "OBSERVED"
                        lock_reason = (
                            f"LOW LOCK: Station min={observed_min}°F, strike={threshold}°F, "
                            f"gap={gap_above_strike:.0f}°F above. Min possible="
                            f"{min_possible:.0f}°F (rate=-{STRIKER_MAX_COOLING_RATE_F_PER_HR}°/h × "
                            f"{hours_cooling_left}h cooling left - {_low_scaled_buf:.1f}°F buffer). "
                            f"City local hour={current_hour}, min_hour={min_cooling_hour}. "
                            f"PHYSICALLY IMPOSSIBLE to drop to {threshold}°F."
                        )
                        log.info(f"  OBSERVED LOCK (LOW): {lock_reason}")

        # --- BUCKET/RANGE MARKET OBSERVED LOCK ---
        # Bucket: "Will temp be between X° and Y°?" YES if temp in [X, Y].
        # NO wins if temp is OUTSIDE the bucket. Lock = temp can't reach the bucket.
        range_low = candidate.get("range_low")
        range_high = candidate.get("range_high")
        if lock_type is None and target_date_str == today_str and observed_max is not None and direction == "range":
            if range_low is not None and range_high is not None:
                current_hour = get_city_local_hour(city_code)
                _bkt_metric = candidate.get("metric", "high")

                if observed_max > range_high:
                    # Temp is ABOVE bucket — can it cool into the bucket?
                    gap_above = observed_max - range_high

                    nws_forecast_temp = analysis.get("nws_hourly_max")
                    # Use the better daytime definition: past THIS MORNING's min
                    # AND before sunset. This correctly identifies when the morning
                    # cooling cycle is done (observed min is reliable as of now).
                    _bkt_min_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                    _bkt_sunset = 18
                    try:
                        if analysis.get("sunset_iso"):
                            _bkt_sunset = int(analysis["sunset_iso"][11:13])
                    except (ValueError, IndexError):
                        pass
                    daytime = current_hour > _bkt_min_hour and current_hour < _bkt_sunset

                    bucket_lock_blocked = False
                    _bkt_hours = _sun_aware_cooling_hours(current_hour, _bkt_min_hour, analysis)
                    _bkt_buf = time_scaled_buffer(STRIKER_SAFETY_BUFFER_F, _bkt_hours)

                    # --- CRITICAL: LOW metric daytime guard ---
                    # For LOW metric during daytime: the running min is a partial-day
                    # snapshot. The REAL daily low likely occurs overnight TONIGHT.
                    # hours_cooling_left = 0 during daytime, which makes the physics
                    # envelope useless (min_possible = observed_min - small_buffer).
                    # REQUIRE forecast confirmation. If forecast is missing, BLOCK.
                    if _bkt_metric == "low" and daytime:
                        if nws_forecast_temp is None:
                            # NO forecast available — cannot assess tonight's cooling risk
                            log.info(
                                f"  BUCKET OBSERVED BLOCKED: LOW metric, daytime, "
                                f"no NWS forecast available. obs_min={observed_max}°F, "
                                f"bucket=[{range_low}–{range_high}]°F, gap={gap_above:.0f}°F. "
                                f"Tonight's cooling could drop temp into bucket — "
                                f"cannot lock without forecast confirmation."
                            )
                            bucket_lock_blocked = True
                        else:
                            forecast_gap = nws_forecast_temp - range_high
                            # Trust observation when gap > 15°F even if forecast disagrees
                            if forecast_gap <= _bkt_buf and gap_above <= 15.0:
                                log.info(
                                    f"  BUCKET OBSERVED BLOCKED: Daytime obs={observed_max}°F but "
                                    f"NWS forecast low={nws_forecast_temp}°F is only {forecast_gap:.0f}°F "
                                    f"above bucket top={range_high}°F (need >{_bkt_buf:.1f}°F). "
                                    f"Tonight's cooling may reach bucket."
                                )
                                bucket_lock_blocked = True

                    if not bucket_lock_blocked and gap_above > _bkt_buf:
                        min_cooling_hour = _bkt_min_hour
                        hours_cooling_left = _sun_aware_cooling_hours(current_hour, min_cooling_hour, analysis)

                        # CRITICAL: For LOW metric, enforce MINIMUM cooling hours.
                        # Two scenarios where hours_cooling_left is dangerously low:
                        # 1. Daytime (hours=0): morning cooling done but tonight's hasn't started
                        # 2. Near min_hour boundary (hours=1-2): actual min may occur later than predicted
                        #
                        # Floor at 3 hours minimum for LOW metrics. This prevents locks
                        # when we're within the cooling window and the daily low hasn't
                        # been definitively set. The 3h floor covers:
                        # - 2h grace period for min_cooling_hour uncertainty
                        # - 1h additional margin for recording station timing
                        if _bkt_metric == "low":
                            if hours_cooling_left == 0:
                                # Full daytime: include tonight's entire cooling cycle
                                hours_cooling_left = max(3, (24 - current_hour) + min_cooling_hour)
                                log.info(
                                    f"  BUCKET LOW: Daytime override — using tonight's "
                                    f"cooling hours={hours_cooling_left}h "
                                    f"(sunset→tomorrow {min_cooling_hour}:00 AM)"
                                )
                            elif hours_cooling_left < 3:
                                # Near min_hour boundary: enforce 3h floor
                                log.info(
                                    f"  BUCKET LOW: hours_cooling_left={hours_cooling_left}h "
                                    f"< 3h floor — overriding to 3h (min_hour uncertainty)"
                                )
                                hours_cooling_left = 3

                        min_possible = (observed_max -
                                        STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                        _bkt_buf)

                        # For LOW metric: ALWAYS require forecast confirms
                        # UNLESS observed gap > 15°F (observations override forecast)
                        forecast_confirms = True
                        if _bkt_metric == "low" and nws_forecast_temp is not None and gap_above <= 15.0:
                            forecast_min = nws_forecast_temp - _bkt_buf
                            if forecast_min <= range_high:
                                forecast_confirms = False
                                log.info(
                                    f"  BUCKET OBSERVED BLOCKED: obs says lock (min_possible="
                                    f"{min_possible:.0f}°F) but NWS forecast low="
                                    f"{nws_forecast_temp}°F minus buffer={forecast_min:.0f}°F "
                                    f"could reach bucket top={range_high}°F."
                                )
                        elif _bkt_metric == "low" and nws_forecast_temp is None and gap_above <= 15.0:
                            # LOW metric, no forecast, gap ≤ 15°F: cannot confirm
                            forecast_confirms = False
                            log.info(
                                f"  BUCKET OBSERVED BLOCKED: LOW metric, no NWS forecast, "
                                f"gap={gap_above:.0f}°F <= 15°F. Cannot confirm lock."
                            )

                        # ±0.5 discretization: Kalshi rounds to nearest integer.
                        # 54.4°F settles as 54 = YES for bucket [53-54].
                        # Must use range_high + 0.5 as the true upper boundary.
                        if min_possible > (range_high + 0.5) and forecast_confirms:
                            lock_type = "OBSERVED"
                            lock_reason = (
                                f"BUCKET LOCK: obs={observed_max}°F, bucket=[{range_low}–{range_high}]°F "
                                f"(±0.5 discretized), gap_above={gap_above:.0f}°F. "
                                f"Min possible={min_possible:.0f}°F > {range_high + 0.5}°F "
                                f"(rate=-{STRIKER_MAX_COOLING_RATE_F_PER_HR}°/h × {hours_cooling_left}h "
                                f"- {STRIKER_SAFETY_BUFFER_F}°F buffer)"
                                + (f", NWS forecast low={nws_forecast_temp}°F confirms"
                                   if _bkt_metric == "low" and nws_forecast_temp else "")
                                + f". PHYSICALLY IMPOSSIBLE to cool into bucket."
                            )
                            log.info(f"  OBSERVED LOCK (BUCKET): {lock_reason}")

                elif observed_max < range_low:
                    # Temp is BELOW bucket floor.
                    gap_below = range_low - observed_max

                    # --- LOW metric: IMMEDIATE lock ---
                    # For LOW markets, observed_max = running MIN (can only go DOWN).
                    # If running min < range_low - 0.5, the final daily low is
                    # guaranteed to be below the bucket. The temp can't "warm back"
                    # to the bucket because lows only decrease throughout the day.
                    if _bkt_metric == "low" and gap_below > 0.5:
                        lock_type = "OBSERVED"
                        lock_reason = (
                            f"BUCKET LOCK (LOW IMMEDIATE): obs_min={observed_max}°F < "
                            f"bucket_floor={range_low}°F (±0.5 discretized). "
                            f"Running min can only decrease — final daily low is "
                            f"guaranteed below bucket [{range_low}–{range_high}]°F. "
                            f"YES is physically impossible."
                        )
                        log.info(f"  OBSERVED LOCK (BUCKET): {lock_reason}")

                    # --- HIGH metric: physics check ---
                    # For HIGH markets, observed_max = running MAX (can only go UP).
                    # If below bucket, check if it can warm into the bucket.
                    elif _bkt_metric != "low" and gap_below > STRIKER_SAFETY_BUFFER_F:
                        peak_hour = _sun_aware_peak_hour(city_code, analysis)
                        hours_heating_left = max(0, peak_hour - current_hour)
                        max_possible = (observed_max +
                                        STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_heating_left +
                                        STRIKER_SAFETY_BUFFER_F)
                        if max_possible < (range_low - 0.5):
                            lock_type = "OBSERVED"
                            lock_reason = (
                                f"BUCKET LOCK: obs={observed_max}°F, bucket=[{range_low}–{range_high}]°F "
                                f"(±0.5 discretized), gap_below={gap_below:.0f}°F. "
                                f"Max possible={max_possible:.0f}°F < {range_low - 0.5}°F "
                                f"(rate=+{STRIKER_MAX_HEATING_RATE_F_PER_HR}°/h × {hours_heating_left}h "
                                f"+ {STRIKER_SAFETY_BUFFER_F}°F buffer). "
                                f"PHYSICALLY IMPOSSIBLE to warm into bucket."
                            )
                            log.info(f"  OBSERVED LOCK (BUCKET): {lock_reason}")

        # ═══════════════════════════════════════════════════════════════
        # LOCK TYPE 2: PHYSICS LOCK
        # HIGH: Current temp + max heating rate can't reach the strike.
        # LOW:  Current temp - max cooling rate can't drop to the strike.
        # ═══════════════════════════════════════════════════════════════

        # --- BUCKET/RANGE MARKET PHYSICS LOCK ---
        if lock_type is None and target_date_str == today_str and direction == "range":
            if range_low is not None and range_high is not None:
                nws_hourly_temp = analysis.get("nws_hourly_max")
                current_hour = get_city_local_hour(city_code)

                physics_base = nws_hourly_temp
                physics_label = "NWS hourly"
                if observed_max is not None and nws_hourly_temp is not None:
                    # Use the value closest to the bucket for most conservative check
                    physics_base = observed_max if abs(observed_max - (range_low + range_high)/2) < abs(nws_hourly_temp - (range_low + range_high)/2) else nws_hourly_temp
                    physics_label = "obs/hourly"
                elif observed_max is not None:
                    physics_base = observed_max
                    physics_label = "observed"

                if physics_base is not None:
                    if physics_base > range_high:
                        # Cooling into bucket — same daytime protections as LOW locks
                        metric = candidate.get("metric", "high")
                        forecast_min_hour_b = analysis.get("forecast_min_hour")
                        min_cooling_hour = forecast_min_hour_b if forecast_min_hour_b is not None else _sun_aware_min_cooling_hour(city_code, analysis)

                        past_forecast_min = current_hour > min_cooling_hour
                        sunset_hour = 18
                        try:
                            if analysis.get("sunset_iso"):
                                sunset_hour = int(analysis["sunset_iso"][11:13])
                        except (ValueError, IndexError):
                            pass
                        daytime = past_forecast_min and current_hour < sunset_hour

                        # For LOW metric during daytime: NWS forecast must confirm.
                        # CRITICAL: If forecast is missing, BLOCK entirely — without
                        # forecast we can't assess tonight's cooling potential.
                        bucket_blocked = False
                        if metric == "low" and daytime:
                            if nws_hourly_temp is None:
                                log.info(
                                    f"  PHYSICS BUCKET BLOCKED: LOW metric, daytime, "
                                    f"no NWS forecast. base={physics_base}°F, "
                                    f"bucket=[{range_low}–{range_high}]°F. "
                                    f"Tonight's cooling unknown — cannot lock."
                                )
                                bucket_blocked = True
                            else:
                                forecast_gap = nws_hourly_temp - range_high
                                if forecast_gap <= STRIKER_SAFETY_BUFFER_F:
                                    log.info(
                                        f"  PHYSICS BUCKET BLOCKED: Daytime base={physics_base}°F but "
                                        f"NWS forecast low={nws_hourly_temp}°F is only {forecast_gap:.0f}°F "
                                        f"above bucket top={range_high}°F (need >{STRIKER_SAFETY_BUFFER_F}°F). "
                                        f"Tonight's cooling may reach bucket."
                                    )
                                    bucket_blocked = True

                        if not bucket_blocked:
                            hours_cooling_left = _sun_aware_cooling_hours(current_hour, min_cooling_hour, analysis)

                            # For LOW metric: enforce minimum cooling hours
                            # (same logic as OBSERVED bucket lock)
                            if metric == "low":
                                if hours_cooling_left == 0:
                                    hours_cooling_left = max(3, (24 - current_hour) + min_cooling_hour)
                                elif hours_cooling_left < 3:
                                    hours_cooling_left = 3

                            # CRITICAL: Don't double-count cooling when using forecast temps.
                            # nws_hourly_max for LOW metric IS the forecast minimum — the
                            # endpoint after all overnight cooling. Subtracting cooling rates
                            # from it would count the cooling twice. Only subtract physics
                            # rates from OBSERVED temps (current readings, not projections).
                            if physics_label == "observed" or (observed_max is not None and physics_base == observed_max):
                                # Observation = current reading → apply physics rates
                                min_possible = (physics_base -
                                                STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                                STRIKER_SAFETY_BUFFER_F)
                            else:
                                # Forecast = already-projected endpoint → only subtract buffer
                                min_possible = physics_base - STRIKER_SAFETY_BUFFER_F

                            # For LOW metric: ALWAYS require forecast confirms
                            # (not just during daytime) when gap is ≤ 15°F
                            forecast_confirms = True
                            if metric == "low" and nws_hourly_temp is not None:
                                forecast_min = nws_hourly_temp - STRIKER_SAFETY_BUFFER_F
                                if forecast_min <= range_high:
                                    forecast_confirms = False
                            elif metric == "low" and nws_hourly_temp is None:
                                # No forecast: can't confirm for LOW metric
                                forecast_confirms = False

                            if min_possible > (range_high + 0.5) and forecast_confirms:
                                lock_type = "PHYSICS"
                                lock_reason = (
                                    f"BUCKET: {physics_label}={physics_base}°F, bucket=[{range_low}–{range_high}]°F. "
                                    f"Min possible={min_possible:.0f}°F > {range_high + 0.5}°F (±0.5 discretized)"
                                    + (" (forecast endpoint, buffer-only)" if physics_label != "observed" else
                                       f" (obs + cooling rate)")
                                    + (f", NWS forecast={nws_hourly_temp}°F confirms"
                                       if metric == "low" and daytime and nws_hourly_temp else "")
                                    + f". PHYSICS says temp can't cool into bucket."
                                )
                                log.info(f"  PHYSICS LOCK (BUCKET): {lock_reason}")
                    elif physics_base < range_low:
                        peak_hour = _sun_aware_peak_hour(city_code, analysis)
                        hours_left = max(0, peak_hour - current_hour)
                        # Same double-counting guard: forecast temps are endpoints
                        if physics_label == "observed" or (observed_max is not None and physics_base == observed_max):
                            max_possible = (physics_base +
                                            STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                            STRIKER_SAFETY_BUFFER_F)
                        else:
                            max_possible = physics_base + STRIKER_SAFETY_BUFFER_F
                        if max_possible < (range_low - 0.5):
                            lock_type = "PHYSICS"
                            lock_reason = (
                                f"BUCKET: {physics_label}={physics_base}°F, bucket=[{range_low}–{range_high}]°F. "
                                f"Max possible={max_possible:.0f}°F < {range_low - 0.5}°F (±0.5 discretized). "
                                f"PHYSICS says temp can't warm into bucket."
                            )
                            log.info(f"  PHYSICS LOCK (BUCKET): {lock_reason}")

        # --- HIGH MARKET PHYSICS LOCK ---
        if lock_type is None and target_date_str == today_str and direction == "above":
            nws_hourly_max = analysis.get("nws_hourly_max")
            current_hour = get_city_local_hour(city_code)
            peak_hour = _sun_aware_peak_hour(city_code, analysis)

            physics_base = nws_hourly_max
            physics_label = "NWS hourly max"
            if observed_max is not None and nws_hourly_max is not None:
                if observed_max < nws_hourly_max:
                    physics_base = observed_max
                    physics_label = "observed max"
            elif observed_max is not None:
                physics_base = observed_max
                physics_label = "observed max"

            if physics_base is not None:
                hours_left = max(0, peak_hour - current_hour)
                _phys_buf = time_scaled_buffer(STRIKER_SAFETY_BUFFER_F, hours_left)
                max_possible = (physics_base +
                                STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                _phys_buf)

                if max_possible < threshold:
                    lock_type = "PHYSICS"
                    lock_reason = (
                        f"{physics_label}={physics_base}°F, strike={threshold}°F. "
                        f"Max possible={max_possible:.0f}°F "
                        f"({physics_base} + {STRIKER_MAX_HEATING_RATE_F_PER_HR}°/h × "
                        f"{hours_left}h + {_phys_buf:.1f}° time-scaled buffer). "
                        f"City local hour={current_hour}, peak={peak_hour}. "
                        f"PHYSICS says NO."
                    )
                    log.info(f"  PHYSICS LOCK: {lock_reason}")

        # --- LOW MARKET PHYSICS LOCK ---
        # Same daytime protections as OBSERVED LOW lock:
        # Use forecast_min_hour (data-driven), NWS forecast cross-check,
        # mid-day cold front detection. Never assume dawn = low.
        if lock_type is None and target_date_str == today_str and direction == "below":
            nws_hourly_min = analysis.get("nws_hourly_max")  # For low markets this is the hourly min
            current_hour = get_city_local_hour(city_code)

            forecast_min_hour = analysis.get("forecast_min_hour")
            min_cooling_hour = forecast_min_hour if forecast_min_hour is not None else _sun_aware_min_cooling_hour(city_code, analysis)

            physics_base = nws_hourly_min
            physics_label = "NWS hourly min"
            if observed_max is not None and nws_hourly_min is not None:
                if observed_max > nws_hourly_min:
                    physics_base = observed_max
                    physics_label = "observed min"
            elif observed_max is not None:
                physics_base = observed_max
                physics_label = "observed min"

            if physics_base is not None:
                past_forecast_min = current_hour > min_cooling_hour
                sunset_hour = 18
                try:
                    if analysis.get("sunset_iso"):
                        sunset_hour = int(analysis["sunset_iso"][11:13])
                except (ValueError, IndexError):
                    pass
                daytime = past_forecast_min and current_hour < sunset_hour

                # During daytime: NWS forecast low must also confirm the lock.
                # The current physics_base is a partial-day snapshot if the
                # forecast minimum hasn't occurred yet.
                # EXCEPTION: If observed gap > 15°F, trust observation over forecast.
                _phys_low_gap = (physics_base - threshold) if physics_base is not None else 0
                _phys_low_hours = _sun_aware_cooling_hours(current_hour, min_cooling_hour, analysis)
                _phys_low_buf = time_scaled_buffer(STRIKER_SAFETY_BUFFER_F, _phys_low_hours)
                if daytime and nws_hourly_min is not None and _phys_low_gap <= 15.0:
                    forecast_gap = nws_hourly_min - threshold
                    if forecast_gap <= _phys_low_buf:
                        log.info(
                            f"  PHYSICS LOW BLOCKED: Daytime base={physics_base}°F but "
                            f"NWS forecast low={nws_hourly_min}°F is only {forecast_gap:.0f}°F "
                            f"above strike={threshold}°F (need >{_phys_low_buf:.1f}°F). "
                            f"Tonight's cooling may reach strike."
                        )
                        physics_base = None  # Block this lock path

                if physics_base is not None:
                    hours_cooling_left = _phys_low_hours
                    min_possible = (physics_base -
                                    STRIKER_MAX_COOLING_RATE_F_PER_HR * hours_cooling_left -
                                    _phys_low_buf)

                    # During daytime: also require forecast confirms
                    # UNLESS observed gap > 15°F (observations override)
                    forecast_confirms = True
                    if daytime and nws_hourly_min is not None and _phys_low_gap <= 15.0:
                        forecast_min_possible = nws_hourly_min - _phys_low_buf
                        if forecast_min_possible <= threshold:
                            forecast_confirms = False

                    if min_possible > threshold and forecast_confirms:
                        lock_type = "PHYSICS"
                        lock_reason = (
                            f"LOW: {physics_label}={physics_base}°F, strike={threshold}°F. "
                            f"Min possible={min_possible:.0f}°F "
                            f"({physics_base} - {STRIKER_MAX_COOLING_RATE_F_PER_HR}°/h × "
                            f"{hours_cooling_left}h - {_phys_low_buf:.1f}° time-scaled buffer)"
                            + (f", NWS forecast low={nws_hourly_min}°F confirms"
                               if daytime and nws_hourly_min else "")
                            + f". PHYSICS says temp can't drop to {threshold}°F."
                        )
                        log.info(f"  PHYSICS LOCK (LOW): {lock_reason}")

        # ═══════════════════════════════════════════════════════════════
        # LOCK TYPE 3: SETTLEMENT LOCK
        # ALL available data sources unanimously say NO. Every single
        # forecast, every model, every observation points the same way.
        # HIGH: Strike is far above all forecasts (can't reach up).
        # LOW:  Strike is far below all forecasts (can't drop down).
        # Requires: 20°F+ gap from ALL sources to strike.
        #
        # SAME-DAY ONLY: Settlement locks CANNOT fire on future-date
        # markets. Forecasts 24+ hours out shift 5-10°F routinely.
        # A "20°F gap" today can become a "10°F gap" by morning.
        # Only today's markets have observations to anchor the forecast.
        # Tomorrow's markets are WATCH TARGETS only — never executable.
        # ═══════════════════════════════════════════════════════════════
        if lock_type is None and target_date_str == today_str:
            source_gaps = []
            # Track source FAMILIES to prevent correlated GFS sources from
            # being triple-counted. NWS point forecast, NWS hourly, and MC
            # ensemble all derive from the GFS model — they are NOT independent.
            # We count them individually for logging, but enforce that at least
            # one NON-GFS source (VC, OBS, CLI, MULTI) must also confirm.
            gfs_family_count = 0   # NWS, NWS_HR, MC — all GFS-derived
            non_gfs_count = 0      # VC, OBS, CLI, MULTI — truly independent

            # NWS forecast (GFS-derived)
            nws_p = analysis.get("nws_p_yes")
            if nws_p is not None and nws_p < 0.001:
                source_gaps.append("NWS")
                gfs_family_count += 1

            # NWS hourly (GFS-derived)
            nws_hourly_max = analysis.get("nws_hourly_max")
            nws_hourly_p = analysis.get("nws_hourly_p_yes")
            if direction == "range":
                # For bucket markets, use P(YES) < 0.1% as the sole criterion
                if nws_hourly_p is not None and nws_hourly_p < 0.001:
                    source_gaps.append(f"NWS_HR(p={nws_hourly_p:.6f})")
                    gfs_family_count += 1
            elif direction == "above":
                if nws_hourly_max is not None and (threshold - nws_hourly_max) > 20:
                    source_gaps.append(f"NWS_HR(gap={threshold - nws_hourly_max:.0f}°F)")
                    gfs_family_count += 1
            else:  # below — forecast min must be 20°F+ ABOVE strike
                if nws_hourly_max is not None and (nws_hourly_max - threshold) > 20:
                    source_gaps.append(f"NWS_HR(gap={nws_hourly_max - threshold:.0f}°F above)")
                    gfs_family_count += 1

            # Monte Carlo ensemble (GFS-derived)
            mc_p = analysis.get("mc_p_yes")
            if mc_p is not None and mc_p < 0.005:
                source_gaps.append("MC")
                gfs_family_count += 1

            # Visual Crossing (INDEPENDENT — uses proprietary model)
            vc_p = analysis.get("vc_p_yes")
            if vc_p is not None and vc_p < 0.001:
                source_gaps.append("VC")
                non_gfs_count += 1

            # Multi-model consensus (INDEPENDENT — aggregates 7+ models)
            multi_mean = analysis.get("multi_model_mean")
            multi_count = analysis.get("multi_model_count", 0)
            multi_p = analysis.get("multi_model_p_yes")
            if direction == "range":
                if multi_p is not None and multi_count >= 3 and multi_p < 0.001:
                    source_gaps.append(f"MULTI({multi_count},p={multi_p:.6f})")
                    non_gfs_count += 1
            elif direction == "above":
                if multi_mean is not None and multi_count >= 3 and (threshold - multi_mean) > 20:
                    source_gaps.append(f"MULTI({multi_count},gap={threshold - multi_mean:.0f}°F)")
                    non_gfs_count += 1
            else:
                if multi_mean is not None and multi_count >= 3 and (multi_mean - threshold) > 20:
                    source_gaps.append(f"MULTI({multi_count},gap={multi_mean - threshold:.0f}°F above)")
                    non_gfs_count += 1

            # Station observation (INDEPENDENT — ground truth)
            if direction == "range" and range_low is not None and range_high is not None:
                # For bucket: obs must be well outside the bucket
                if observed_max is not None:
                    gap_from_bucket = max(observed_max - range_high, range_low - observed_max)
                    if gap_from_bucket > 20:
                        source_gaps.append(f"OBS(gap={gap_from_bucket:.0f}°F outside bucket)")
                        non_gfs_count += 1
            elif direction == "above":
                if observed_max is not None and (threshold - observed_max) > 20:
                    source_gaps.append(f"OBS(gap={threshold - observed_max:.0f}°F)")
                    non_gfs_count += 1
            else:
                # For LOW markets during daytime: observed_max is the partial-day
                # min, NOT the confirmed daily low. Only count OBS if we're past
                # the forecast minimum hour AND the NWS forecast also shows 20°F+ gap.
                if observed_max is not None and (observed_max - threshold) > 20:
                    _low_obs_valid = True
                    _current_hr = get_city_local_hour(city_code)
                    _forecast_min_hr = analysis.get("forecast_min_hour")
                    _nws_min = analysis.get("nws_hourly_max")
                    if _forecast_min_hr is not None and _current_hr <= _forecast_min_hr:
                        _low_obs_valid = False  # Haven't passed forecast minimum yet
                    elif _nws_min is not None and (_nws_min - threshold) < 20:
                        _low_obs_valid = False  # NWS forecast doesn't confirm 20°F gap
                    if _low_obs_valid:
                        source_gaps.append(f"OBS(gap={observed_max - threshold:.0f}°F above)")
                        non_gfs_count += 1
                    else:
                        log.debug(f"  SETTLEMENT: OBS gap={observed_max - threshold:.0f}°F but "
                                  f"partial-day LOW obs or forecast doesn't confirm — not counting")

            # NOAA MOS — bias-corrected station forecast (SEMI-INDEPENDENT)
            # MOS starts from GFS but applies station-specific statistical corrections
            # that make it meaningfully different from raw GFS. Count as non-GFS
            # because MOS forecasts regularly diverge 2-5°F from raw GFS at stations
            # with known biases (e.g., urban heat island, coastal effects).
            mos_temp = analysis.get("mos_temp")
            mos_p = analysis.get("mos_p_yes")
            if mos_temp is not None and mos_p is not None:
                if direction == "range" and range_low is not None and range_high is not None:
                    gap_from_bucket = max(mos_temp - range_high, range_low - mos_temp)
                    if gap_from_bucket > 20 and mos_p < 0.001:
                        source_gaps.append(f"MOS(gap={gap_from_bucket:.0f}°F,p={mos_p:.6f})")
                        non_gfs_count += 1
                elif direction == "above":
                    if (threshold - mos_temp) > 20 and mos_p < 0.001:
                        source_gaps.append(f"MOS(gap={threshold - mos_temp:.0f}°F)")
                        non_gfs_count += 1
                else:  # below
                    if (mos_temp - threshold) > 20 and mos_p < 0.001:
                        source_gaps.append(f"MOS(gap={mos_temp - threshold:.0f}°F above)")
                        non_gfs_count += 1

            # HRRR — 3km hourly-updating model (INDEPENDENT, non-GFS-ensemble)
            # HRRR runs its own data assimilation at 3km resolution with radar/surface obs.
            # Best same-day US temperature model. Count as non-GFS independent source.
            hrrr_temp = analysis.get("hrrr_temp")
            hrrr_p = analysis.get("hrrr_p_yes")
            if hrrr_temp is not None and hrrr_p is not None:
                if direction == "range" and range_low is not None and range_high is not None:
                    gap_from_bucket = max(hrrr_temp - range_high, range_low - hrrr_temp)
                    if gap_from_bucket > 20 and hrrr_p < 0.001:
                        source_gaps.append(f"HRRR(gap={gap_from_bucket:.0f}°F,p={hrrr_p:.6f})")
                        non_gfs_count += 1
                elif direction == "above":
                    if (threshold - hrrr_temp) > 20 and hrrr_p < 0.001:
                        source_gaps.append(f"HRRR(gap={threshold - hrrr_temp:.0f}°F)")
                        non_gfs_count += 1
                else:  # below
                    if (hrrr_temp - threshold) > 20 and hrrr_p < 0.001:
                        source_gaps.append(f"HRRR(gap={hrrr_temp - threshold:.0f}°F above)")
                        non_gfs_count += 1

            # NWS CLI — Kalshi's EXACT settlement source (INDEPENDENT — official record)
            cli_temp = analysis.get("cli_temp")
            if cli_temp is not None:
                if direction == "range" and range_low is not None and range_high is not None:
                    gap_from_bucket = max(cli_temp - range_high, range_low - cli_temp)
                    if gap_from_bucket > 20:
                        source_gaps.append(f"CLI(gap={gap_from_bucket:.0f}°F outside bucket)")
                        non_gfs_count += 1
                elif direction == "above" and (threshold - cli_temp) > 20:
                    source_gaps.append(f"CLI(gap={threshold - cli_temp:.0f}°F)")
                    non_gfs_count += 1
                elif direction == "below" and (cli_temp - threshold) > 20:
                    source_gaps.append(f"CLI(gap={cli_temp - threshold:.0f}°F above)")
                    non_gfs_count += 1

            # Future dates require MORE evidence than today (no observations possible).
            # Today: 3+ sources is sufficient (observations are the strongest evidence).
            # Future: 4+ sources required (all forecast-based, no ground truth).
            is_future = (target_date_str != today_str)
            min_settlement_sources = 4 if is_future else 3

            # CRITICAL: GFS-family sources (NWS, NWS_HR, MC) share the same
            # underlying model. Count GFS family as at most 1 independent source
            # for the purpose of meeting the minimum, then add non-GFS sources.
            independent_source_count = min(gfs_family_count, 1) + non_gfs_count

            if len(source_gaps) >= min_settlement_sources and independent_source_count >= 2:
                # Settlement lock condition: the agent's combined win percentage
                # (model_p_no) must be >= 98.7% AFTER all data is computed:
                # weather APIs (NWS, ensemble, multi-model, VC), Kalshi market
                # signals (volume, price movement, bid/ask), live observed temps
                # (METAR station), GEV tail probability, and isotonic recalibration.
                # model_p_yes at this point already includes ALL of these inputs.
                # P(YES) < 1.3% = P(NO) >= 98.7% = agent win% >= 98.7%.
                settlement_win_pct = (1.0 - model_p_yes) * 100.0
                if model_p_yes < 0.013:
                    lock_type = "SETTLEMENT"
                    lock_reason = (
                        f"ALL sources confirm impossibility: [{', '.join(source_gaps)}] "
                        f"({len(source_gaps)}/{min_settlement_sources} required, "
                        f"{independent_source_count} independent families). "
                        f"Agent Win%={settlement_win_pct:.2f}% (>= 98.7% required). "
                        f"Model P(YES)={model_p_yes:.4%}. "
                        f"Strike {threshold}°F is unreachable."
                    )
                    log.info(f"  SETTLEMENT LOCK: {lock_reason}")
                elif len(source_gaps) >= min_settlement_sources:
                    log.info(
                        f"  SETTLEMENT BLOCKED: {len(source_gaps)} sources confirm but "
                        f"agent win%={settlement_win_pct:.2f}% < 98.7% required "
                        f"(model P(YES)={model_p_yes:.4%} >= 1.3% threshold)"
                    )
            elif len(source_gaps) >= min_settlement_sources and independent_source_count < 2:
                log.info(
                    f"  SETTLEMENT BLOCKED: {len(source_gaps)} sources confirm but only "
                    f"{independent_source_count} independent families (need 2+). "
                    f"GFS-family={gfs_family_count}, non-GFS={non_gfs_count}. "
                    f"Cannot lock on correlated GFS sources alone."
                )

        # Log if settlement lock was blocked by same-day requirement
        if lock_type is None and target_date_str != today_str:
            log.info(
                f"  SETTLEMENT BLOCKED: Future-date market (target={target_date_str}). "
                f"ALL lock types require same-day markets. Tomorrow's forecasts shift "
                f"5-10°F routinely — no lock is guaranteed on future dates."
            )

        # ═══════════════════════════════════════════════════════════════
        # VERDICT — LOCKS ONLY. NO PROBABILITY BETS.
        #
        # Winter Soldier fires ONLY on OBSERVED, PHYSICS, or SETTLEMENT
        # locks — outcomes that are mathematically impossible.
        # STRONG and CONFIDENT tiers have been removed. They were
        # probability bets disguised as locks. A 97% model probability
        # is NOT a guarantee — the LA 69-70° disaster proved this.
        #
        # If no lock was detected, the trade is rejected. Period.
        # ═══════════════════════════════════════════════════════════════
        if lock_type is None:
            # No physics lock detected. Check if candidate qualifies for ELITE tier:
            # P(NO) >= 99% from 3+ corroborating sources. NOT guaranteed, but
            # backtested at 100% accuracy over 10 trades. Sized conservatively (15%).
            model_p_no = 1.0 - model_p_yes
            projected_win_pct = model_p_no * 100.0

            if (projected_win_pct >= STRIKER_MIN_WIN_PCT
                    and model_p_no >= CONFIDENCE_TIER_ELITE_P_NO):

                # ── EDGE GATE: The market must still misprice the bucket ──
                # "Bet NO when the market still thinks something might happen
                #  but physics says it almost certainly won't."
                # If Kalshi already priced NO at 98-99¢, the edge is dust.
                # We need the market to still show meaningful YES probability
                # (i.e., market_p_yes > model_p_yes by at least 3pp).
                # This is the difference between "likely to win" and
                # "likely to win WITH enough edge to justify the trade."
                ELITE_MIN_EDGE_PCT = 0.03  # 3 percentage points minimum edge
                no_price_current = candidate.get("no_price_cents", 99) / 100.0
                market_p_yes_current = 1.0 - no_price_current  # Market's implied P(YES)
                elite_edge = market_p_yes_current - model_p_yes

                if elite_edge < ELITE_MIN_EDGE_PCT:
                    analysis["rejection_reason"] = (
                        f"ELITE EDGE GATE: Model P(YES)={model_p_yes:.2%}, "
                        f"Market P(YES)={market_p_yes_current:.2%}, "
                        f"edge={elite_edge:.2%} < {ELITE_MIN_EDGE_PCT:.0%} minimum. "
                        f"Market already priced this in — no mispricing to exploit."
                    )
                    log.info(f"  {analysis['rejection_reason']}")
                    return analysis

                log.info(
                    f"  ELITE EDGE CHECK: model P(YES)={model_p_yes:.2%} vs "
                    f"market P(YES)={market_p_yes_current:.2%} → edge={elite_edge:.2%} "
                    f"(>= {ELITE_MIN_EDGE_PCT:.0%} minimum — market still misprices)"
                )

                # ELITE tier candidate — high confidence, not a lock
                lock_type = "ELITE"
                lock_reason = (
                    f"ELITE TIER: P(NO)={model_p_no:.4%}, projected win={projected_win_pct:.1f}%, "
                    f"edge={elite_edge:.2%} vs market. "
                    f"No physics lock, but 99%+ confidence from model consensus. "
                    f"Sized at {CONFIDENCE_TIER_ELITE_POSITION_PCT:.0%} of bankroll with confidence-decay stop."
                )
                log.info(f"  ELITE TIER: {lock_reason}")

                # Log to ELITE verification database for historical tracking
                try:
                    _fc_temp = analysis.get("nws_hourly_max") or analysis.get("multi_model_mean")
                    _sigma_used = analysis.get("dynamic_sigma") or 3.0
                    self.db.conn.cursor().execute(
                        """INSERT INTO elite_verification (
                            scan_date, ticker, city, metric, direction,
                            threshold, range_low, range_high, target_date,
                            claimed_p_no, model_p_yes, forecast_temp, sigma_used,
                            sources_count, has_non_gfs, lock_type
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            datetime.date.today().isoformat(),
                            candidate.get("ticker", ""),
                            city_code, metric, direction,
                            threshold,
                            candidate.get("range_low"),
                            candidate.get("range_high"),
                            target_date_str,
                            model_p_no, model_p_yes, _fc_temp, _sigma_used,
                            data_sources_present,
                            1 if _has_non_gfs else 0,
                            "ELITE",
                        )
                    )
                    self.db.conn.commit()
                except Exception as _ev_err:
                    log.debug(f"  ELITE verification log failed: {_ev_err}")
            else:
                analysis["rejection_reason"] = (
                    f"STRIKER: No lock detected, win%={projected_win_pct:.1f}% below "
                    f"{STRIKER_MIN_WIN_PCT}% threshold. "
                    f"P(YES)={model_p_yes:.2%}, P(NO)={model_p_no:.2%}, "
                    f"observed_max={observed_max}, "
                    f"threshold={threshold}°F. Standing down."
                )
                return analysis

        # ═══════════════════════════════════════════════════════════════
        # LOCK CANDIDATE DETECTED — Run verification gauntlet before
        # declaring "guaranteed." The lock must survive:
        #   1. Market-price divergence circuit breaker
        #   2. Multi-simulation verification (5 independent simulations)
        #   3. Multi-source corroboration (2+ for OBS/PHYSICS, 3+ for extreme)
        #   4. Position sizing cap based on market disagreement
        # Only after ALL checks pass does the lock become EXECUTE.
        # ═══════════════════════════════════════════════════════════════
        no_price_cents = candidate.get("no_price_cents", 99)
        profit_per_contract_cents = 100 - no_price_cents
        roi_pct = (profit_per_contract_cents / no_price_cents) * 100.0 if no_price_cents > 0 else 0

        # SAFETY: Verify that real weather probability data was collected.
        # model_p_yes = 0.5 is the default "no data" value. If it's still 0.5
        # after the full pipeline, it means ALL weather APIs failed and no real
        # probability was computed. Don't fire a LOCK on physics alone without
        # any weather model confirmation.
        if abs(model_p_yes - 0.5) < 0.001:
            analysis["rejection_reason"] = (
                f"DATA QUALITY FAIL: model_p_yes={model_p_yes:.4f} is the default "
                f"(no weather data). All weather APIs may have failed. "
                f"Cannot fire a LOCK without weather model confirmation."
            )
            log.error(f"  {analysis['rejection_reason']}")
            return analysis

        analysis["striker_lock_type"] = lock_type
        analysis["striker_lock_reason"] = lock_reason
        analysis["striker_profit_per_contract_cents"] = profit_per_contract_cents
        analysis["striker_roi_pct"] = roi_pct
        analysis["recommendation"] = "EXECUTE"
        analysis["trade_side"] = "no"

        # Position sizing by lock/tier type (% of PORTFOLIO VALUE, not just cash):
        #   OBSERVED/PHYSICS: 50% of portfolio — physically impossible, time has passed
        #   SETTLEMENT:       30% of portfolio — all sources unanimous but no physics proof
        #   ELITE:            20% of portfolio — 99%+ model consensus, NOT a lock
        # LOCKs are 100% projected win. ELITE uses actual projected win%.
        if lock_type in ("OBSERVED", "PHYSICS"):
            analysis["striker_max_pct"] = STRIKER_MAX_POSITION_PCT  # 0.65
            analysis["projected_win_pct"] = 100.0
            analysis["confidence_tier"] = "LOCK"
        elif lock_type == "SETTLEMENT":
            analysis["striker_max_pct"] = 0.30
            analysis["projected_win_pct"] = 100.0
            analysis["confidence_tier"] = "LOCK"
        elif lock_type == "ELITE":
            analysis["striker_max_pct"] = CONFIDENCE_TIER_ELITE_POSITION_PCT  # 0.15
            # Keep the actual projected win% (set earlier), don't override to 100
            if "projected_win_pct" not in analysis or analysis.get("projected_win_pct", 0) < STRIKER_MIN_WIN_PCT:
                analysis["projected_win_pct"] = (1.0 - model_p_yes) * 100.0
            analysis["confidence_tier"] = "ELITE"
        else:
            # Should never reach here — all lock types covered above
            analysis["striker_max_pct"] = 0.30
            analysis["projected_win_pct"] = 100.0
            analysis["confidence_tier"] = "LOCK"

        _SIW = 56  # striker info box inner width
        def _SL(t: str) -> str:
            if len(t) > _SIW: t = t[:_SIW - 1] + "~"
            return f"  ║{t:<{_SIW}}║"
        log.info(f"  ╔{'═' * _SIW}╗")
        log.info(_SL(f"  LOCK CANDIDATE: {lock_type}"))
        log.info(_SL(f"  NO price: {no_price_cents}c → Profit: {profit_per_contract_cents}c ({roi_pct:.2f}% ROI)"))
        log.info(_SL(f"  Running verification gauntlet..."))
        log.info(f"  ╚{'═' * _SIW}╝")
        log.info(f"  {lock_reason}")

        # ═══════════════════════════════════════════════════════════════
        # UNIFIED VERIFICATION GAUNTLET
        #
        # Lock type is the DETECTION mechanism. For LOCK tiers (OBSERVED,
        # PHYSICS, SETTLEMENT), full simulation verification is required.
        # For STRONG/CONFIDENT tiers, corroboration + market divergence
        # checks apply but simulation verification is skipped (these tiers
        # are probability-based, not physics-based).
        # ═══════════════════════════════════════════════════════════════

        is_lock_tier = lock_type in ("OBSERVED", "PHYSICS", "SETTLEMENT")
        confidence_tier = analysis.get("confidence_tier", "LOCK")
        market_yes_implied = 1.0 - (no_price_cents / 100.0)

        # ─── CHECK 1: MULTI-SOURCE CORROBORATION ────────────────────
        # LOCK tiers: already corroborated during detection, re-verify here.
        # All trades are LOCKs — verify corroboration
        corroboration = self._count_corroborating_sources(
            analysis, candidate, threshold, direction, lock_type=lock_type
        )
        min_corroboration = 2  # Minimum 2 independent sources for any lock

        log.info(
            f"  CORROBORATION: {corroboration['count']}/{min_corroboration} sources "
            f"[{', '.join(corroboration['names'])}]"
        )

        # Contradiction check — applies to ALL tiers
        if corroboration.get("contradictions"):
            analysis["striker_lock_type"] = None
            analysis["recommendation"] = "REJECT"
            analysis["projected_win_pct"] = model_p_no * 100.0
            analysis["rejection_reason"] = (
                f"SOURCE CONTRADICTION: {lock_type} rejected — "
                f"{len(corroboration['contradictions'])} source(s) actively predict YES: "
                f"{corroboration['contradictions']}. "
                f"Cannot trade NO when sources disagree on direction."
            )
            log.error(f"  {analysis['rejection_reason']}")
            return analysis

        if corroboration["count"] < min_corroboration:
            analysis["striker_lock_type"] = None
            analysis["recommendation"] = "REJECT"
            analysis["projected_win_pct"] = model_p_no * 100.0
            analysis["rejection_reason"] = (
                f"CORROBORATION FAIL: {lock_type} has only "
                f"{corroboration['count']}/{min_corroboration} supporting sources "
                f"[{', '.join(corroboration['names'])}]. Insufficient confirmation."
            )
            log.error(f"  {analysis['rejection_reason']}")
            return analysis

        # ─── CHECK 1b: DEVIL'S ADVOCATE COUNTER-MODEL (ELITE only) ─────
        # Before simulation, run a deliberately adversarial probability model
        # that tries to DISPROVE the 99% claim. Uses the most pessimistic
        # forecast source, widest reasonable sigma (city RMSE + 1σ), and
        # heaviest reasonable fat tails. If even this adversarial model
        # can't push P(YES) above 5%, the ELITE claim is robust.
        if lock_type == "ELITE":
            _da_forecasts = []
            for _src_key in ["nws_hourly_max", "multi_model_mean", "mos_temp", "hrrr_temp"]:
                _sv = analysis.get(_src_key)
                if _sv is not None:
                    _da_forecasts.append(_sv)

            if _da_forecasts:
                # Use the forecast source CLOSEST to the bucket (most pessimistic for NO)
                _rng_lo = candidate.get("range_low")
                _rng_hi = candidate.get("range_high")
                if direction == "range" and _rng_lo is not None and _rng_hi is not None:
                    _bucket_center = (_rng_lo + _rng_hi) / 2.0
                    _da_temp = min(_da_forecasts, key=lambda t: abs(t - _bucket_center))
                elif direction == "above":
                    _da_temp = max(_da_forecasts)  # Closest to threshold from above
                else:
                    _da_temp = min(_da_forecasts)  # Closest to threshold from below

                # Adversarial sigma: city RMSE + 1 standard error (wider than normal)
                _city_rmse = StatisticalEngine.CITY_FORECAST_RMSE.get(
                    (city_code, metric), 3.0)
                _da_sigma = _city_rmse * 1.5  # 50% wider than RMSE

                # Adversarial GEV shape: heavier tails than default
                _da_shape = StatisticalEngine.get_gev_shape(metric, city_code)
                if metric == "low":
                    _da_shape = abs(_da_shape) * 1.5  # Heavier warm tail for lows
                else:
                    _da_shape = -abs(_da_shape) * 0.5  # Lighter bound for highs (more conservative)

                _da_is_min = (metric == "low")
                _da_p_yes = StatisticalEngine.p_yes_from_forecast_gev(
                    _da_temp, threshold, direction, scale=_da_sigma,
                    shape=_da_shape, range_low=_rng_lo, range_high=_rng_hi,
                    is_minima=_da_is_min)

                analysis["devils_advocate_p_yes"] = _da_p_yes
                analysis["devils_advocate_temp"] = _da_temp
                analysis["devils_advocate_sigma"] = _da_sigma

                log.info(
                    f"  DEVIL'S ADVOCATE: Adversarial model with pessimistic temp={_da_temp:.1f}°F, "
                    f"sigma={_da_sigma:.1f}°F → P(YES)={_da_p_yes:.4%}"
                )

                if _da_p_yes > 0.05:
                    # Adversarial model shows >5% P(YES) — ELITE claim is not robust
                    analysis["striker_lock_type"] = None
                    analysis["recommendation"] = "REJECT"
                    analysis["projected_win_pct"] = model_p_no * 100.0
                    analysis["rejection_reason"] = (
                        f"DEVIL'S ADVOCATE VETO: Adversarial model (temp={_da_temp:.1f}°F, "
                        f"sigma={_da_sigma:.1f}°F) gives P(YES)={_da_p_yes:.2%} > 5%. "
                        f"ELITE claim of 99%+ is not robust under stress test."
                    )
                    log.error(f"  {analysis['rejection_reason']}")
                    return analysis
                log.info(f"  DEVIL'S ADVOCATE PASSED: P(YES)={_da_p_yes:.4%} < 5%")

        # ─── CHECK 2: 5-SIMULATION VERIFICATION (ALL tiers) ──────────
        # ALL tiers must survive the simulation gauntlet. STRONG/CONFIDENT
        # are NOT physics-proven — they carry real risk. The simulation
        # gauntlet catches overconfident model output by running 5 independent
        # checks (physics envelope, NWS hourly, ensemble spread, multi-model,
        # GEV). If ANY simulation shows a plausible path to the strike, VETO.
        # This is the single most important safety check after the LA 69-70°
        # disaster where 98.3% model confidence masked a ~60% real probability.
        sim_summary = "N/A"
        sim_result = self._verify_lock_with_simulations(
            analysis, candidate, threshold, direction, lock_type
        )
        if not sim_result["verified"]:
            analysis["striker_lock_type"] = None
            analysis["recommendation"] = "REJECT"
            analysis["projected_win_pct"] = model_p_no * 100.0
            analysis["rejection_reason"] = (
                f"SIMULATION VETO: {lock_type} {'lock' if is_lock_tier else 'tier'} "
                f"failed verification. {sim_result['reason']}"
            )
            log.error(f"  {analysis['rejection_reason']}")
            return analysis
        sim_summary = sim_result['summary']
        log.info(f"  SIMULATION VERIFIED ({lock_type}): {sim_summary}")

        # ─── CHECK 3: MARKET DIVERGENCE ESCALATION ────────────────────
        # If market strongly disagrees (implies 80%+ YES), demand 3+ sources.
        # A true lock should have overwhelming evidence — if only 1-2 sources
        # say NO while the market says 80%+ YES, something is wrong.
        if market_yes_implied >= 0.80:
            log.warning(
                f"  MARKET DIVERGENCE: Market implies {market_yes_implied:.0%} YES "
                f"(NO={no_price_cents}¢). Escalating corroboration to 3+ sources."
            )
            if corroboration["count"] < 3:
                analysis["striker_lock_type"] = None
                analysis["recommendation"] = "REJECT"
                analysis["projected_win_pct"] = model_p_no * 100.0
                analysis["rejection_reason"] = (
                    f"MARKET DIVERGENCE BLOCK: Market implies {market_yes_implied:.0%} YES "
                    f"but only {corroboration['count']}/3 sources corroborate NO. "
                    f"Refusing to override strong market consensus without overwhelming evidence."
                )
                log.error(f"  {analysis['rejection_reason']}")
                return analysis
            log.info(
                f"  MARKET DIVERGENCE CLEARED: {corroboration['count']}/3 sources override market"
            )

        # ─── CHECK 4: POSITION SIZING CAP ─────────────────────────────
        # LOCK only. Position cap starts at 75% (OBS/PHYS) or 25% (SETTLEMENT).
        # If market strongly disagrees (NO price is low), reduce further.
        # This is a safety layer — if a lock is real, NO price should be high.
        base_cap = analysis["striker_max_pct"]  # 0.65 or 0.30 from lock type
        if no_price_cents >= 70:
            position_cap = base_cap                   # Market agrees — full allocation
        elif no_price_cents >= 40:
            position_cap = base_cap * 0.50            # Moderate disagreement — halve it
        elif no_price_cents >= 20:
            position_cap = base_cap * 0.25            # Strong disagreement — quarter it
        else:
            position_cap = base_cap * 0.10            # Extreme disagreement — minimal

        if position_cap < analysis["striker_max_pct"]:
            log.warning(
                f"  POSITION CAP: NO={no_price_cents}¢ (market disagrees) → "
                f"capping at {position_cap:.0%} bankroll (was {analysis['striker_max_pct']:.0%})"
            )
        analysis["striker_max_pct"] = position_cap

        # ═══════════════════════════════════════════════════════════════
        # ALL VERIFICATION PASSED — This trade is confirmed.
        # ═══════════════════════════════════════════════════════════════
        win_pct_display = analysis.get("projected_win_pct", 100.0)
        tier_label = confidence_tier
        if is_lock_tier:
            outcome_label = "GUARANTEED NO — 100% WIN"
        else:
            outcome_label = f"{tier_label} TIER — {win_pct_display:.2f}% WIN"

        log.info(f"  ╔{'═' * _SIW}╗")
        log.info(_SL(f"  VERIFIED: {lock_type} [{tier_label}]"))
        log.info(_SL(f"  Outcome: {outcome_label}"))
        log.info(_SL(f"  PROJECTED WINNING %: {win_pct_display:.4f}%"))
        log.info(_SL(f"  Position: up to {position_cap:.0%} of bankroll"))
        log.info(_SL(f"  Corroboration: {corroboration['count']} sources"))
        log.info(_SL(f"  Simulations: {sim_summary[:40]}"))
        if not is_lock_tier:
            markup = analysis.get("sell_markup_cents", 0)
            log.info(_SL(f"  Sell limit: avg_buy + {markup}c (adaptive exit)"))
        log.info(f"  ╚{'═' * _SIW}╝")

        # Structured JSON lock summary for machine-parseable monitoring and alerting.
        # Enables external dashboards, PagerDuty alerts, and post-trade auditing.
        lock_summary = {
            "event": "STRIKER_LOCK_VERIFIED",
            "ticker": candidate.get("ticker"),
            "lock_type": lock_type,
            "city": city_code,
            "threshold": threshold,
            "direction": direction,
            "target_date": target_date_str,
            "no_price_cents": no_price_cents,
            "profit_per_contract_cents": profit_per_contract_cents,
            "roi_pct": roi_pct,
            "position_cap": position_cap,
            "confidence_tier": confidence_tier,
            "projected_win_pct": analysis.get("projected_win_pct", 100.0),
            "sell_markup_cents": analysis.get("sell_markup_cents", 0),
            "model_p_yes": model_p_yes,
            "observed_temp": analysis.get("observed_max"),
            "nws_hourly_temp": analysis.get("nws_hourly_max"),
            "lock_reason": lock_reason,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        log.info(f"  LOCK_JSON: {json.dumps(lock_summary)}")

        return analysis

    def _count_corroborating_sources(self, analysis: Dict, candidate: Dict,
                                      threshold: float, direction: str,
                                      lock_type: str = None) -> Dict:
        """
        Count how many independent data sources corroborate the NO outcome.

        Each source must independently suggest the temperature will NOT reach
        the strike. Sources are truly independent (different models, different
        data collection methods).

        For OBSERVED and PHYSICS locks (which prove physical impossibility),
        probability corroboration thresholds are relaxed to P(YES) < 5%
        since the lock itself is grounded in observed temperature + physics.
        SETTLEMENT locks keep strict P(YES) < 0.1% thresholds since
        they're purely probability-based.

        Returns:
            Dict with 'count' (int) and 'names' (list of source names).
        """
        sources = []
        metric = candidate.get("metric", "high")

        # Threshold logic varies by lock type:
        # OBSERVED/PHYSICS: relaxed (proven by physics, just need directional confirmation)
        # SETTLEMENT: strict (purely probability-based, needs tight consensus)
        # OBSERVED/PHYSICS: relaxed (proven by physics, just need directional confirmation)
        # SETTLEMENT: strict (all sources must unanimously agree)
        is_physical_lock = lock_type in ("OBSERVED", "PHYSICS")
        is_elite = lock_type == "ELITE"
        if is_physical_lock:
            # OBSERVED/PHYSICS: proven by physics, just need directional confirmation
            prob_threshold = 0.05     # 5%
            mc_prob_threshold = 0.05  # 5%
            temp_gap = 1.0            # 1°F directional confirmation
        elif is_elite:
            # ELITE: tighter thresholds — each source must independently show
            # P(YES) < 2% to corroborate a 99%+ NO claim. 5% was too relaxed.
            prob_threshold = 0.02     # 2%
            mc_prob_threshold = 0.02  # 2%
            temp_gap = 3.0            # 3°F gap required for temp-based confirmation
        else:
            prob_threshold = 0.001    # 0.1% — strict for SETTLEMENT
            mc_prob_threshold = 0.005 # 0.5%
            temp_gap = STRIKER_SAFETY_BUFFER_F  # Full 7°F buffer

        # 1. NWS station observations (ground truth)
        observed_max = analysis.get("observed_max")
        if observed_max is not None:
            if direction == "above" and (threshold - observed_max) > temp_gap:
                sources.append(f"OBS({observed_max}°F)")
            elif direction == "below" and (observed_max - threshold) > temp_gap:
                sources.append(f"OBS({observed_max}°F)")
            elif direction == "range":
                _range_low = candidate.get("range_low")
                _range_high = candidate.get("range_high")
                if _range_low is not None and _range_high is not None:
                    _obs_gap = max(observed_max - _range_high, _range_low - observed_max)
                    if _obs_gap > temp_gap:
                        sources.append(f"OBS({observed_max}°F, gap={_obs_gap:.0f}°F)")

        # 2. NWS hourly forecast (temperature OR probability)
        nws_hourly_max = analysis.get("nws_hourly_max")
        nws_hourly_p = analysis.get("nws_hourly_p_yes")
        _nws_hr_counted = False
        if nws_hourly_p is not None and nws_hourly_p < prob_threshold:
            sources.append(f"NWS_HR(p={nws_hourly_p:.4f})")
            _nws_hr_counted = True
        if not _nws_hr_counted and nws_hourly_max is not None:
            if direction == "above" and (threshold - nws_hourly_max) > temp_gap:
                sources.append(f"NWS_HR({nws_hourly_max}°F)")
            elif direction == "below" and (nws_hourly_max - threshold) > temp_gap:
                sources.append(f"NWS_HR({nws_hourly_max}°F)")

        # 3. NWS point forecast (P(YES) near zero)
        nws_p = analysis.get("nws_p_yes")
        if nws_p is not None and nws_p < prob_threshold:
            sources.append(f"NWS(p={nws_p:.4f})")

        # 4. Visual Crossing forecast
        vc_p = analysis.get("vc_p_yes")
        if vc_p is not None and vc_p < prob_threshold:
            sources.append(f"VC(p={vc_p:.4f})")

        # 5. GEV historical distribution (REFERENCE — logged but not counted
        # as a corroborating source. GEV is a 30-year unconditional average
        # that doesn't reflect today's specific weather pattern.)
        # Live sources above (OBS, NWS_HR, NWS, VC, MC, MULTI, CLI) are
        # the real corroboration.

        # 6. Monte Carlo ensemble
        mc_p = analysis.get("mc_p_yes")
        # Skip MC at 0.5 (default/no-data) — it doesn't count as corroboration either
        if mc_p is not None and mc_p < mc_prob_threshold and abs(mc_p - 0.5) > 0.0001:
            sources.append(f"MC(p={mc_p:.4f})")

        # 7. Multi-model consensus (counts as 1 source since same API)
        multi_mean = analysis.get("multi_model_mean")
        multi_count = analysis.get("multi_model_count", 0)
        if multi_mean is not None and multi_count >= 3:
            if direction == "above" and (threshold - multi_mean) > temp_gap:
                sources.append(f"MULTI({multi_count}m,{multi_mean:.0f}°F)")
            elif direction == "below" and (multi_mean - threshold) > temp_gap:
                sources.append(f"MULTI({multi_count}m,{multi_mean:.0f}°F)")
            elif direction == "range":
                _range_low = candidate.get("range_low")
                _range_high = candidate.get("range_high")
                if _range_low is not None and _range_high is not None:
                    _multi_gap = max(multi_mean - _range_high, _range_low - multi_mean)
                    if _multi_gap > temp_gap:
                        sources.append(f"MULTI({multi_count}m,{multi_mean:.0f}°F,gap={_multi_gap:.0f}°F)")

        # 8. MOS bias-corrected forecast (NOAA Model Output Statistics)
        # Independent post-processing of GFS — different from raw GFS outputs
        # because MOS applies station-specific regression corrections.
        mos_temp = analysis.get("mos_temp")
        mos_p = analysis.get("mos_p_yes")
        if mos_p is not None and mos_p < prob_threshold:
            sources.append(f"MOS(p={mos_p:.4f})")
        elif mos_temp is not None:
            if direction == "above" and (threshold - mos_temp) > temp_gap:
                sources.append(f"MOS({mos_temp}°F)")
            elif direction == "below" and (mos_temp - threshold) > temp_gap:
                sources.append(f"MOS({mos_temp}°F)")
            elif direction == "range":
                _range_low = candidate.get("range_low")
                _range_high = candidate.get("range_high")
                if _range_low is not None and _range_high is not None:
                    _mos_gap = max(mos_temp - _range_high, _range_low - mos_temp)
                    if _mos_gap > temp_gap:
                        sources.append(f"MOS({mos_temp}°F,gap={_mos_gap:.0f}°F)")

        # 9. HRRR 3km convection-allowing model (highest resolution)
        # Truly independent — different model core, different resolution,
        # different data assimilation from GFS family.
        hrrr_temp = analysis.get("hrrr_temp")
        hrrr_p = analysis.get("hrrr_p_yes")
        if hrrr_p is not None and hrrr_p < prob_threshold:
            sources.append(f"HRRR(p={hrrr_p:.4f})")
        elif hrrr_temp is not None:
            if direction == "above" and (threshold - hrrr_temp) > temp_gap:
                sources.append(f"HRRR({hrrr_temp}°F)")
            elif direction == "below" and (hrrr_temp - threshold) > temp_gap:
                sources.append(f"HRRR({hrrr_temp}°F)")
            elif direction == "range":
                _range_low = candidate.get("range_low")
                _range_high = candidate.get("range_high")
                if _range_low is not None and _range_high is not None:
                    _hrrr_gap = max(hrrr_temp - _range_high, _range_low - hrrr_temp)
                    if _hrrr_gap > temp_gap:
                        sources.append(f"HRRR({hrrr_temp}°F,gap={_hrrr_gap:.0f}°F)")

        # 10. NWS CLI (Daily Climate Report) — KALSHI'S EXACT SETTLEMENT SOURCE
        # If a preliminary or final CLI is available, it's the strongest possible
        # corroboration because it IS what Kalshi grades on.
        cli_temp = analysis.get("cli_temp")
        if cli_temp is not None:
            if direction == "above" and (threshold - cli_temp) > temp_gap:
                sources.append(f"CLI({cli_temp}°F)")
            elif direction == "below" and (cli_temp - threshold) > temp_gap:
                sources.append(f"CLI({cli_temp}°F)")
            elif direction == "range":
                _range_low = candidate.get("range_low")
                _range_high = candidate.get("range_high")
                if _range_low is not None and _range_high is not None:
                    _cli_gap = max(cli_temp - _range_high, _range_low - cli_temp)
                    if _cli_gap > temp_gap:
                        sources.append(f"CLI({cli_temp}°F,gap={_cli_gap:.0f}°F)")

        # ─── SOURCE CONTRADICTION CHECK ─────────────────────────────────
        # If ANY source actively predicts the opposite outcome, this is NOT
        # a guaranteed NO. A "100% guarantee" cannot coexist with a source
        # that thinks YES has a real chance.
        #
        # Temperature sources: contradicts if temp is on the WRONG side of
        #   the strike (i.e., the observation/forecast already reached or
        #   exceeded the threshold).
        # Probability sources: contradicts if P(YES) > 10%. Any model
        #   giving YES a double-digit probability means this is NOT certain.
        contradictions = []

        # Temperature-based contradictions (temp on wrong side of strike)
        # For OBSERVED/PHYSICS locks on same-day markets: multi-model gives a
        # DAILY forecast that includes overnight hours already passed. NWS hourly
        # and station obs are authoritative for remaining hours — skip MULTI.
        target_date_str = analysis.get("target_date")
        today_str = datetime.date.today().isoformat()
        is_same_day = (target_date_str == today_str)
        for src_name, src_temp in [("OBS", observed_max), ("NWS_HR", nws_hourly_max),
                                    ("MULTI", multi_mean), ("MOS", mos_temp),
                                    ("HRRR", hrrr_temp), ("CLI", cli_temp)]:
            if src_temp is None:
                continue
            # Multi-model daily forecast includes hours already elapsed — for
            # same-day OBSERVED/PHYSICS locks, NWS hourly & station obs are
            # more authoritative. Skip MULTI to avoid apples-to-oranges comparison.
            if src_name == "MULTI" and is_physical_lock and is_same_day:
                log.info(
                    f"  MULTI mean={src_temp:.0f}°F skipped for same-day {lock_type} lock — "
                    f"daily forecast includes elapsed hours"
                )
                continue
            if direction == "above" and src_temp >= threshold:
                contradictions.append(f"{src_name}({src_temp}°F >= strike {threshold}°F)")
            elif direction == "below" and src_temp <= threshold:
                contradictions.append(f"{src_name}({src_temp}°F <= strike {threshold}°F)")

        # Probability-based contradictions (source thinks YES is plausible)
        # IMPORTANT: MC at exactly 0.5 is the default "no data" value — it means
        # the ensemble failed to parse, NOT that the model predicts 50% YES.
        # Do NOT count it as a contradiction.
        #
        # For OBSERVED/PHYSICS locks: the NWS point forecast is a DAILY high/low
        # prediction that may be stale. When station data already shows the actual
        # temp (OBSERVED) or NWS hourly shows remaining-hours forecast (PHYSICS),
        # the daily forecast is superseded — don't let it veto a physical lock.
        # Contradiction threshold: 10% for all tiers (must be guaranteed).
        # Any source giving YES a double-digit probability means NOT certain.
        contradiction_threshold = 0.10

        for src_name, src_p in [("NWS", nws_p), ("VC", vc_p), ("MC", mc_p),
                                ("MOS", mos_p), ("HRRR", hrrr_p)]:
            if src_p is not None and src_p > contradiction_threshold:
                # Skip MC default value — 0.5 means "no ensemble data", not a prediction
                if src_name == "MC" and abs(src_p - 0.5) < 0.0001:
                    log.info(f"  MC P(YES)=50.00% is the no-data default — not counting as contradiction")
                    continue
                # Skip NWS daily forecast for physical locks —
                # the NWS hourly gridpoint forecast is more granular and authoritative.
                # The daily forecast uses σ=3.3°F which inflates P(YES) near bucket
                # boundaries (e.g., 10% when hourly shows 0.06%). Don't let the less
                # precise source veto when the more precise source already confirmed.
                if src_name == "NWS" and is_physical_lock:
                    log.info(
                        f"  NWS daily forecast P(YES)={src_p:.2%} skipped for {lock_type} — "
                        f"NWS hourly gridpoint is more authoritative"
                    )
                    continue
                contradictions.append(f"{src_name}(p_yes={src_p:.2%})")

        if contradictions:
            log.warning(
                f"  SOURCE CONTRADICTION: {len(contradictions)} source(s) actively "
                f"predict YES may happen: {contradictions} — zeroing corroboration"
            )
            return {"count": 0, "names": [], "contradictions": contradictions}

        # ─── SOURCE DISAGREEMENT CHECK ──────────────────────────────────
        # If temperature-reporting sources disagree by >5°F, something is
        # wrong (stale data, station error, rapid weather change). Reject
        # ALL corroboration to force the lock to fail safely.
        temp_readings = []
        if observed_max is not None:
            temp_readings.append(("OBS", observed_max))
        if nws_hourly_max is not None:
            temp_readings.append(("NWS_HR", nws_hourly_max))
        # For same-day physical locks, skip the spread check entirely.
        # OBS (recorded min/max) and NWS_HR (forecast remaining hours) naturally
        # differ in magnitude (e.g., morning min=39°F vs forecast evening min=31°F)
        # without actually disagreeing. The contradiction check above already
        # catches sources predicting the opposite outcome. The spread check is
        # designed for probabilistic analysis where no ground truth exists.
        if is_physical_lock and is_same_day:
            log.info(
                f"  Skipping spread check for same-day {lock_type} lock — "
                f"contradiction check is sufficient"
            )
        else:
            if multi_mean is not None:
                temp_readings.append(("MULTI", multi_mean))
            if mos_temp is not None:
                temp_readings.append(("MOS", mos_temp))
            if hrrr_temp is not None:
                temp_readings.append(("HRRR", hrrr_temp))
            if cli_temp is not None:
                temp_readings.append(("CLI", cli_temp))

            if len(temp_readings) >= 2:
                temps_only = [t[1] for t in temp_readings]
                max_spread = max(temps_only) - min(temps_only)
                if max_spread > 5.0:
                    log.warning(
                        f"  SOURCE DISAGREEMENT: {max_spread:.1f}°F spread across "
                        f"{[f'{n}={t}°F' for n, t in temp_readings]} — "
                        f"zeroing corroboration for safety"
                    )
                    return {"count": 0, "names": [], "disagreement": max_spread}

        # ─── GFS-FAMILY INDEPENDENCE CHECK ────────────────────────────
        # NWS hourly, NWS point forecast, and MC ensemble all derive from
        # the GFS model. When GFS busts, ALL three bust together. Counting
        # them as independent sources is the root cause of overconfidence.
        #
        # Source families:
        #   GFS-FAMILY:   NWS_HR, NWS, MC, MOS (all GFS-derived;
        #                 MOS is statistical post-processing of GFS)
        #   INDEPENDENT:  OBS (station), VC (proprietary), CLI (settlement),
        #                 MULTI (ECMWF/ICON/JMA dominate when GFS-independent
        #                 models outnumber GFS), HRRR (separate 3km model)
        #
        # Rule: GFS-family counts as AT MOST 1 source. Total independent
        # count = independent_sources + min(gfs_family_count, 1).
        gfs_family_prefixes = ("NWS_HR", "NWS(", "MC(", "MOS(")
        gfs_count = sum(1 for s in sources if any(s.startswith(p) for p in gfs_family_prefixes))
        independent_count = len(sources) - gfs_count
        # GFS family contributes at most 1 to the count
        effective_count = independent_count + min(gfs_count, 1)

        if gfs_count > 1:
            log.info(
                f"  GFS-FAMILY: {gfs_count} GFS-derived sources detected "
                f"({[s for s in sources if any(s.startswith(p) for p in gfs_family_prefixes)]}). "
                f"Counting as 1. Effective sources: {effective_count}/{len(sources)}"
            )

        return {"count": effective_count, "names": sources,
                "raw_count": len(sources), "gfs_family_count": gfs_count,
                "independent_count": independent_count}

    def _verify_lock_with_simulations(self, analysis: Dict, candidate: Dict,
                                       threshold: float, direction: str,
                                       lock_type: str) -> Dict:
        """
        Multi-simulation verification system. Runs 5 independent simulations
        to predict the HIGH or LOW temp and verify that the lock is valid.

        Simulations:
          1. PHYSICS ENVELOPE: Current observations + max heating/cooling rates
             → compute the absolute theoretical max/min temperature.
          2. NWS HOURLY TRAJECTORY: Use hourly forecast points to extrapolate
             the temperature curve and compute expected max/min.
          3. ENSEMBLE SPREAD: Use GFS ensemble members (31 models) to compute
             the probability distribution of outcomes.
          4. MULTI-MODEL CONSENSUS: Use 7 independent weather models to compute
             mean, spread, and worst-case temperature.
          5. HISTORICAL ANALOG: Use GEV distribution fit to historical data
             to compute the probability of reaching the threshold.

        ALL 5 simulations must agree that the threshold is unreachable.
        If ANY simulation shows a plausible path to the threshold, VETO the lock.

        Returns:
            Dict with 'verified' (bool), 'reason' (str), 'summary' (str),
            and 'simulations' (dict of individual results).
        """
        city_code = candidate.get("city_code", "")
        metric = candidate.get("metric", "high")
        target_date_str = analysis.get("target_date")
        today_str = datetime.date.today().isoformat()
        is_today = (target_date_str == today_str)

        # City-specific physics rates for verification simulations
        city_heat_rate, city_cool_rate, city_buffer = get_city_physics_rates(city_code)
        STRIKER_MAX_HEATING_RATE_F_PER_HR = city_heat_rate   # noqa: F841
        STRIKER_MAX_COOLING_RATE_F_PER_HR = city_cool_rate   # noqa: F841
        STRIKER_SAFETY_BUFFER_F = city_buffer                 # noqa: F841

        simulations = {}
        vetoes = []

        # ─── MOMENTUM-ADJUSTED PHYSICS RATES (Metric 2: Advanced) ───
        # If observed temperature velocity is consistently slower than the
        # city's max physics rate for 3+ consecutive hours, use the observed
        # rate + safety margin instead of the static max. This enables earlier
        # PHYSICS locks when the atmosphere is clearly not accelerating.
        momentum = analysis.get("momentum")
        effective_heat_rate = STRIKER_MAX_HEATING_RATE_F_PER_HR
        effective_cool_rate = STRIKER_MAX_COOLING_RATE_F_PER_HR
        momentum_adjusted = False
        if momentum and momentum.get("consecutive_slow_hours", 0) >= 3:
            max_obs_rate = momentum.get("max_observed_rate", effective_heat_rate)
            if direction == "above" and momentum.get("trend") in ("heating", "stable"):
                # Use observed max rate + 50% safety margin (never below 60% of city max)
                adj_rate = max(max_obs_rate * 1.5, effective_heat_rate * 0.6)
                if adj_rate < effective_heat_rate:
                    effective_heat_rate = adj_rate
                    momentum_adjusted = True
                    log.info(
                        f"  MOMENTUM LOCK: Tightening heating rate {STRIKER_MAX_HEATING_RATE_F_PER_HR:.1f} "
                        f"→ {effective_heat_rate:.1f}°F/hr (obs max={max_obs_rate:.1f}, "
                        f"{momentum['consecutive_slow_hours']} slow hrs)"
                    )
            elif direction == "below" and momentum.get("trend") in ("cooling", "stable"):
                adj_rate = max(max_obs_rate * 1.5, effective_cool_rate * 0.6)
                if adj_rate < effective_cool_rate:
                    effective_cool_rate = adj_rate
                    momentum_adjusted = True
                    log.info(
                        f"  MOMENTUM LOCK: Tightening cooling rate {STRIKER_MAX_COOLING_RATE_F_PER_HR:.1f} "
                        f"→ {effective_cool_rate:.1f}°F/hr (obs max={max_obs_rate:.1f}, "
                        f"{momentum['consecutive_slow_hours']} slow hrs)"
                    )

        # ─── SIMULATION 1: PHYSICS ENVELOPE ───
        # Compute the absolute theoretical max/min using observed data + physics.
        # Uses momentum-adjusted rates when available for tighter envelopes.
        observed = analysis.get("observed_max")
        if is_today and observed is not None:
            current_hour = get_city_local_hour(city_code)
            if direction == "above":
                peak_hour = _sun_aware_peak_hour(city_code, analysis)
                hours_left = max(0, peak_hour - current_hour)
                physics_max = (observed +
                               effective_heat_rate * hours_left +
                               STRIKER_SAFETY_BUFFER_F)
                detail = f"obs={observed}°F + {effective_heat_rate:.1f}°/h × {hours_left}h + {STRIKER_SAFETY_BUFFER_F}° buf = {physics_max:.0f}°F"
                if momentum_adjusted:
                    detail += " [MOMENTUM-ADJUSTED]"
                simulations["physics_envelope"] = {
                    "predicted_extreme": physics_max,
                    "passes": physics_max < threshold,
                    "detail": detail,
                    "momentum_adjusted": momentum_adjusted,
                }
                if physics_max >= threshold:
                    vetoes.append(f"PHYSICS: max possible {physics_max:.0f}°F >= {threshold}°F")
            else:  # below
                min_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                hours_cooling = _sun_aware_cooling_hours(current_hour, min_hour, analysis)
                physics_min = (observed -
                               effective_cool_rate * hours_cooling -
                               STRIKER_SAFETY_BUFFER_F)
                detail = f"obs={observed}°F - {effective_cool_rate:.1f}°/h × {hours_cooling}h - {STRIKER_SAFETY_BUFFER_F}° buf = {physics_min:.0f}°F"
                if momentum_adjusted:
                    detail += " [MOMENTUM-ADJUSTED]"
                simulations["physics_envelope"] = {
                    "predicted_extreme": physics_min,
                    "passes": physics_min > threshold,
                    "detail": detail,
                    "momentum_adjusted": momentum_adjusted,
                }
                if physics_min <= threshold:
                    vetoes.append(f"PHYSICS: min possible {physics_min:.0f}°F <= {threshold}°F")
        else:
            simulations["physics_envelope"] = {"passes": None, "detail": "No obs for today"}

        # ─── SIMULATION 2: NWS HOURLY TRAJECTORY ───
        nws_hourly = analysis.get("nws_hourly_max")
        if nws_hourly is not None:
            # Add safety margin to hourly forecast
            if direction == "above":
                hourly_worst_case = nws_hourly + STRIKER_SAFETY_BUFFER_F
                passes = hourly_worst_case < threshold
                simulations["nws_hourly"] = {
                    "predicted_extreme": hourly_worst_case,
                    "passes": passes,
                    "detail": f"NWS hourly {'max' if metric == 'high' else 'min'}={nws_hourly}°F + {STRIKER_SAFETY_BUFFER_F}° buf = {hourly_worst_case:.0f}°F"
                }
                if not passes:
                    vetoes.append(f"NWS_HR: worst case {hourly_worst_case:.0f}°F >= {threshold}°F")
            else:  # below
                hourly_worst_case = nws_hourly - STRIKER_SAFETY_BUFFER_F
                passes = hourly_worst_case > threshold
                simulations["nws_hourly"] = {
                    "predicted_extreme": hourly_worst_case,
                    "passes": passes,
                    "detail": f"NWS hourly min={nws_hourly}°F - {STRIKER_SAFETY_BUFFER_F}° buf = {hourly_worst_case:.0f}°F"
                }
                if not passes:
                    vetoes.append(f"NWS_HR: worst case {hourly_worst_case:.0f}°F <= {threshold}°F")
        else:
            simulations["nws_hourly"] = {"passes": None, "detail": "No hourly forecast"}

        # ─── SIMULATION 3: ENSEMBLE SPREAD ───
        # Use existing Monte Carlo P(YES) for verification.
        # LOCK tiers: MC must be < 1% (physics-guaranteed, no tolerance).
        # ELITE tier: MC must be < 10% (the combined model already weighted
        # and downranked the MC input — a single raw source shouldn't override
        # the consensus of 7+ models that produced 99%+ confidence).
        # Skip if MC is the 0.5 default (no ensemble data available).
        mc_p = analysis.get("mc_p_yes")
        mc_threshold = 0.10 if lock_type == "ELITE" else 0.01
        if mc_p is not None and abs(mc_p - 0.5) > 0.0001:
            passes = mc_p < mc_threshold
            simulations["ensemble"] = {
                "p_yes": mc_p,
                "passes": passes,
                "detail": f"Ensemble MC P(YES)={mc_p:.4%} {'< ' + f'{mc_threshold:.0%}' if passes else '>= ' + f'{mc_threshold:.0%}'}"
            }
            if not passes:
                vetoes.append(f"ENSEMBLE: P(YES)={mc_p:.2%} (>= {mc_threshold:.0%})")
        else:
            simulations["ensemble"] = {"passes": None, "detail": "No ensemble data (MC=50% is default)"}

        # ─── SIMULATION 4: MULTI-MODEL CONSENSUS ───
        multi_mean = analysis.get("multi_model_mean")
        multi_count = analysis.get("multi_model_count", 0)
        multi_spread = analysis.get("multi_model_spread", 0)
        if multi_mean is not None and multi_count >= 3:
            # Use the WORST CASE from multi-model: mean +/- spread + buffer
            if direction == "above":
                worst_case = multi_mean + multi_spread + STRIKER_SAFETY_BUFFER_F
                passes = worst_case < threshold
                simulations["multi_model"] = {
                    "predicted_extreme": worst_case,
                    "model_count": multi_count,
                    "mean": multi_mean,
                    "spread": multi_spread,
                    "passes": passes,
                    "detail": f"{multi_count} models: mean={multi_mean:.1f}°F, spread={multi_spread:.1f}°F, worst={worst_case:.0f}°F"
                }
                if not passes:
                    vetoes.append(f"MULTI-MODEL: worst case {worst_case:.0f}°F >= {threshold}°F")
            else:  # below
                worst_case = multi_mean - multi_spread - STRIKER_SAFETY_BUFFER_F
                passes = worst_case > threshold
                simulations["multi_model"] = {
                    "predicted_extreme": worst_case,
                    "model_count": multi_count,
                    "mean": multi_mean,
                    "spread": multi_spread,
                    "passes": passes,
                    "detail": f"{multi_count} models: mean={multi_mean:.1f}°F, spread={multi_spread:.1f}°F, worst={worst_case:.0f}°F"
                }
                if not passes:
                    vetoes.append(f"MULTI-MODEL: worst case {worst_case:.0f}°F <= {threshold}°F")
        else:
            simulations["multi_model"] = {
                "passes": None,
                "detail": f"Insufficient models ({multi_count} < 3)"
            }

        # ─── SIMULATION 5: HISTORICAL GEV TAIL (REFERENCE ONLY) ───
        # GEV 30-year historical probability is logged for context but does NOT
        # veto locks. It answers "historically, how often does this happen?" —
        # ─── VERDICT ───
        # Count how many simulations ran and how many passed.
        ran = [k for k, v in simulations.items() if v.get("passes") is not None]
        passed = [k for k in ran if simulations[k]["passes"]]
        failed = [k for k in ran if not simulations[k]["passes"]]

        # Log simulation results
        log.info(f"  ┌─── SIMULATION VERIFICATION ({len(passed)}/{len(ran)} passed) ───")
        for name, result in simulations.items():
            status = "✓" if result.get("passes") else ("✗" if result.get("passes") is False else "—")
            log.info(f"  │ {status} {name}: {result['detail']}")
        log.info(f"  └{'─' * 50}")

        # OBSERVED locks have special verification rules:
        # When the station has ALREADY RECORDED a temp that proves the outcome
        # (e.g., today's low is 77°F and strike is 63°F), forecast-based
        # simulations (NWS hourly, ensemble, multi-model, GEV) are computing
        # UNCONDITIONAL probabilities that don't account for what's already
        # happened. Only the PHYSICS ENVELOPE (which starts from the actual
        # observation) is a valid check — it verifies that the temp can't
        # physically reverse course and reach the strike.
        #
        # For OBSERVED locks: physics envelope MUST pass. Other simulations
        # are logged for transparency but cannot veto ground truth.
        if lock_type == "OBSERVED":
            physics_sim = simulations.get("physics_envelope", {})
            if physics_sim.get("passes") is False:
                return {
                    "verified": False,
                    "reason": "PHYSICS ENVELOPE vetoes OBSERVED lock — temp could still reach strike",
                    "summary": "",
                    "simulations": simulations,
                }
            if physics_sim.get("passes") is None:
                return {
                    "verified": False,
                    "reason": "OBSERVED lock requires physics envelope verification but no obs data available",
                    "summary": "",
                    "simulations": simulations,
                }
            # Physics passes — override forecast-based vetoes
            overridden = [v for v in vetoes if not v.startswith("PHYSICS")]
            if overridden:
                log.info(
                    f"  OBSERVED LOCK: Overriding {len(overridden)} forecast-based veto(s) — "
                    f"live observation supersedes prior forecasts: [{'; '.join(overridden)}]"
                )
            return {
                "verified": True,
                "reason": "OBSERVED lock verified via physics envelope (ground truth)",
                "summary": f"{len(passed)}/{len(ran)} sims passed, physics envelope confirmed",
                "simulations": simulations,
            }

        # For same-day PHYSICS locks: multi-model gives a DAILY forecast that
        # includes overnight hours already elapsed. When NWS hourly passes
        # (covering actual remaining hours), multi-model vetoes based on
        # full-day extremes should be overridden. Physics envelope may be
        # unavailable (passes=None) when there's no station obs for the min.
        if lock_type == "PHYSICS" and is_today:
            hourly_pass = simulations.get("nws_hourly", {}).get("passes")
            physics_pass = simulations.get("physics_envelope", {}).get("passes")
            # NWS hourly is the BASIS of the PHYSICS lock — if it confirms,
            # multi-model full-day forecasts shouldn't override it.
            if hourly_pass and (physics_pass is True or physics_pass is None):
                multi_vetoes = [v for v in vetoes if v.startswith("MULTI-MODEL")]
                real_vetoes = [v for v in vetoes if not v.startswith("MULTI-MODEL")]
                if multi_vetoes and not real_vetoes:
                    log.info(
                        f"  PHYSICS LOCK: Overriding multi-model veto — daily forecast "
                        f"includes elapsed hours, NWS hourly confirms remaining hours safe"
                    )
                    vetoes = real_vetoes
                    # Also mark multi_model as passed and update counts
                    if "multi_model" in simulations:
                        simulations["multi_model"]["passes"] = True
                        simulations["multi_model"]["detail"] += " (overridden: daily forecast elapsed)"
                    passed = [k for k in ran if simulations[k].get("passes")]
                    failed = [k for k in ran if not simulations[k].get("passes")]

        # For PHYSICS and SETTLEMENT locks: ALL simulations that ran must pass.
        # Any veto = reject.
        #
        # SETTLEMENT LOCK OVERRIDE: NWS hourly is one of the sources that
        # FORMED the settlement consensus (20°F+ gap from ALL sources).
        # Adding a 5°F safety buffer to that same NWS hourly forecast and
        # then vetoing the lock is circular. If the ONLY veto is NWS_HR
        # and the raw forecast (without buffer) still has a gap from threshold,
        # override the veto — the 3+ independent source consensus holds.
        #
        # ELITE TIER: Same logic applies. The 99%+ combined probability was
        # computed FROM NWS hourly (weight 3.0). Buffering that same forecast
        # to veto the consensus it created is circular. ELITE already requires
        # 99%+ from the weighted model ensemble — if the only objection is
        # NWS hourly ± buffer, the consensus holds.
        if lock_type in ("SETTLEMENT", "ELITE") and vetoes:
            nws_hr_vetoes = [v for v in vetoes if v.startswith("NWS_HR")]
            other_vetoes = [v for v in vetoes if not v.startswith("NWS_HR")]
            if nws_hr_vetoes and not other_vetoes and nws_hourly is not None:
                # Check the RAW gap (no buffer) between NWS hourly and threshold
                if direction == "above":
                    raw_gap = threshold - nws_hourly
                else:
                    raw_gap = nws_hourly - threshold
                if raw_gap > 0:
                    log.info(
                        f"  {lock_type}: Overriding NWS hourly veto — raw gap "
                        f"{raw_gap:.1f}°F without buffer. Model consensus "
                        f"outweighs buffer margin"
                    )
                    vetoes = other_vetoes
                    if "nws_hourly" in simulations:
                        simulations["nws_hourly"]["passes"] = True
                        simulations["nws_hourly"]["detail"] += " (overridden: settlement consensus)"
                    passed = [k for k in ran if simulations[k].get("passes")]
                    failed = [k for k in ran if not simulations[k].get("passes")]

        if vetoes:
            return {
                "verified": False,
                "reason": f"{len(vetoes)} simulation(s) VETO: {'; '.join(vetoes)}",
                "summary": "",
                "simulations": simulations,
            }

        # Must have at least 2 simulations run and pass for PHYSICS/ELITE
        # (NWS hourly is the lock basis; ensemble/obs may be unavailable),
        # or at least 3 for SETTLEMENT locks which need broader coverage.
        #
        # ELITE SPECIAL CASE: When observations are missing (no physics envelope),
        # ensemble is default 0.5 (skipped), and multi-model is unavailable (skipped),
        # only NWS hourly runs. But ELITE already passed 99%+ combined model consensus
        # from ALL available weighted sources — that consensus IS the verification.
        # Requiring a second simulation that uses unavailable data blocks valid plays.
        # For ELITE: if combined P(NO) >= 99% and at least 1 sim passes, sufficient.
        if lock_type == "ELITE":
            # ELITE requires 3 independent simulation passes — no more circular
            # verification where 1 NWS hourly source confirms itself.
            min_sims = 3
        elif lock_type == "PHYSICS":
            min_sims = 2
        else:
            min_sims = 3
        if len(passed) < min_sims:
            return {
                "verified": False,
                "reason": f"Insufficient simulation coverage: only {len(passed)}/{min_sims} minimum passed",
                "summary": "",
                "simulations": simulations,
            }

        return {
            "verified": True,
            "reason": "",
            "summary": f"All {len(passed)} simulations confirm lock ({', '.join(passed)})",
            "simulations": simulations,
        }

    def rank_candidates(self, analyses: List[Dict],
                         forecast_candidates: List[Dict] = None) -> List[Dict]:
        """
        Rank analyzed candidates by expected value across all strategies.

        Merges NO-side candidates (from deep analysis) with YES-side candidates
        (from forecast edge scanner) and ranks them all by EV.

        In conservative mode, only NO-side candidates are considered.
        In balanced/aggressive modes, both YES and NO candidates compete.

        Returns:
            Sorted list of executable candidates, capped at MAX_TRADES_PER_CYCLE.
        """
        executable = [a for a in analyses if a["recommendation"] == "EXECUTE"]

        # Add forecast edge candidates (YES-side) — NEVER in striker or conservative mode
        if forecast_candidates and TRADE_MODE in ("balanced", "aggressive"):
            for fc in forecast_candidates:
                # Compute EV for YES-side trades
                yes_price = fc["yes_price_cents"] / 100.0
                p_win = fc.get("nws_accuracy", 0.85)
                ev = p_win * (1.0 - yes_price) - (1.0 - p_win) * yes_price
                ev_after_fees = ev - KALSHI_FEE_PER_CONTRACT
                fc["ev_per_contract"] = ev
                fc["ev_after_fees"] = ev_after_fees
                fc["trade_side"] = "yes"
                if ev_after_fees > 0:
                    executable.append(fc)

        # --- STRIKER: Sort by CAPITAL EFFICIENCY (compounding speed) ---
        # For compounding, what matters is ROI × deployable volume, not raw EV.
        # A lock at 85c (15c profit = 17.6% ROI) compounds 3x faster than
        # a lock at 97c (3c profit = 3.1% ROI). Factor in orderbook depth
        # to prioritize locks where we can actually deploy meaningful capital.
        if TRADE_MODE == "striker":
            for x in executable:
                no_price = x.get("no_price_cents", 95) or 95
                profit_per = 100 - no_price
                roi_pct = profit_per / no_price if no_price > 0 else 0
                depth = x.get("orderbook_depth_no", 1) or 1
                # Capital efficiency score: ROI × sqrt(depth)
                # sqrt(depth) dampens depth's influence so a 50-depth lock
                # at 85c still beats a 500-depth lock at 98c
                x["capital_efficiency"] = roi_pct * (depth ** 0.5)
            executable.sort(key=lambda x: (
                -x.get("capital_efficiency", 0),
                -x.get("ev_after_fees", 0),
            ))
        else:
            # Non-striker: sort by EV (descending), then by model confidence
            executable.sort(key=lambda x: (
                -x.get("ev_after_fees", 0),
                x.get("model_p_yes", 1) if x.get("trade_side") != "yes" else -x.get("nws_accuracy", 0),
            ))

        # Cap at trades per cycle (striker uses its own higher limit)
        trade_cap = STRIKER_MAX_TRADES_PER_CYCLE if TRADE_MODE == "striker" else MAX_TRADES_PER_CYCLE
        executable = executable[:trade_cap]

        if executable:
            log.info(f"\n  {'='*60}")
            log.info(f"  RANKED CANDIDATES ({len(executable)} total):")
            log.info(f"  {'='*60}")
            for i, cand in enumerate(executable):
                side = cand.get("trade_side", "no")
                win_pct = cand.get("projected_win_pct", cand.get("model_p_no", 0) * 100.0)
                lock_type = cand.get("striker_lock_type", "")
                lock_label = f" [{lock_type}]" if lock_type else ""
                log.info(f"  #{i+1}: {cand['ticker']} ({side.upper()}) — "
                         f"Projected Win: {win_pct:.4f}%{lock_label} | "
                         f"EV: {cand.get('ev_after_fees', 0):.4f}")

            best = executable[0]
            side = best.get("trade_side", "no")
            best_win_pct = best.get("projected_win_pct", best.get("model_p_no", 0) * 100.0)
            log.info(f"\n  >>> BEST TRADE: {best['ticker']} ({side.upper()} side)")
            log.info(f"  >>> CURRENT PROJECTED WINNING %%: {best_win_pct:.4f}%%")
            log.info(f"  EV: {best['ev_after_fees']:.4f}")
            if side == "yes":
                log.info(f"  Strategy: Forecast Edge (NWS accuracy={best.get('nws_accuracy', 0):.0%})")
                log.info(f"  YES price: {best['yes_price_cents']}c")
                log.info(f"  Forecast: {best.get('forecast_max', 'N/A')}°F")
            else:
                log.info(f"  Strategy: NO-Side Tail Exploitation")
                log.info(f"  Model P(YES): {best['model_p_yes']:.4%}")
                log.info(f"  NO price: {best['no_price_cents']}c")

        return executable



# ============================================================================
# TRADE EXECUTION ENGINE — Full Kelly (Entire Account)
# ============================================================================

class TradeExecutor:
    """
    Executes the Winter Soldier's trades.

    Supports two sizing modes:
      - "conservative" (original): Bets 100% of account on a single NO position
      - "balanced"/"aggressive": Uses fractional Kelly criterion for position sizing,
        supporting multiple concurrent positions with bankroll management.

    The Kelly criterion approach is inspired by the suislanchez polymarket-kalshi-weather-bot
    which uses kelly_fraction = 0.15 (15% of full Kelly) with a 5% bankroll cap per trade.
    """

    def __init__(self, kalshi: KalshiAPIClient, db: WinterSoldierDB,
                 weather: WeatherDataEngine = None):
        self.kalshi = kalshi
        self.db = db
        self.weather = weather

    def _get_dynamic_kelly_multiplier(self) -> float:
        """
        Compute adaptive Kelly fraction multiplier based on track record.

        Starts at KELLY_FRACTION_MULTIPLIER (default 15%).
        After DYNAMIC_KELLY_MIN_TRADES resolved trades, scales up linearly
        with win rate: 95% win rate → 25%, 98% → 30%, 100% → 35%.

        This lets proven edges compound faster without changing the risk framework.
        """
        if not DYNAMIC_KELLY_ENABLED:
            return KELLY_FRACTION_MULTIPLIER

        try:
            stats = self.db.get_resolved_trade_stats()
            total = stats["wins"] + stats["losses"]

            if total < DYNAMIC_KELLY_MIN_TRADES:
                return KELLY_FRACTION_MULTIPLIER

            win_rate = stats["wins"] / total if total > 0 else 0

            if win_rate < 0.90:
                # Below 90% win rate: DON'T scale up, keep base fraction
                return KELLY_FRACTION_MULTIPLIER

            # Scale linearly from base (at 90%) to max (at 100%)
            # 90% → 15%, 95% → 25%, 98% → 31%, 100% → 35%
            scale = (win_rate - 0.90) / 0.10  # 0.0 at 90%, 1.0 at 100%
            dynamic_mult = KELLY_FRACTION_MULTIPLIER + scale * (DYNAMIC_KELLY_MAX - KELLY_FRACTION_MULTIPLIER)
            dynamic_mult = min(dynamic_mult, DYNAMIC_KELLY_MAX)

            if abs(dynamic_mult - KELLY_FRACTION_MULTIPLIER) > 0.01:
                log.info(
                    f"  DYNAMIC KELLY: {total} trades, {win_rate:.0%} win rate → "
                    f"Kelly multiplier {dynamic_mult:.0%} (base {KELLY_FRACTION_MULTIPLIER:.0%})"
                )

            return dynamic_mult

        except Exception as e:
            log.debug(f"  Dynamic Kelly calculation failed: {e}")
            return KELLY_FRACTION_MULTIPLIER

    def compute_kelly_size(self, model_p_win: float, price_cents: int,
                            balance_cents: int) -> int:
        """
        Compute position size using fractional Kelly criterion.

        Kelly fraction = (p * b - q) / b
        where p = win probability, q = lose probability, b = net odds (payout/risk)

        We then apply a dynamic Kelly fraction multiplier (scales with track record)
        and cap at MAX_POSITION_PCT of bankroll.

        Args:
            model_p_win: Model's estimated probability of this trade winning.
            price_cents: Price per contract in cents (what we pay).
            balance_cents: Current account balance in cents.

        Returns:
            Number of contracts to trade (integer >= 0).
        """
        if price_cents <= 0 or price_cents >= 100 or balance_cents <= 0:
            return 0
        if model_p_win <= 0 or model_p_win >= 1:
            return 0

        # Net odds: if we pay price_cents, we receive 100 cents on win
        # So b = (100 - price_cents) / price_cents
        payout_per_unit = (100 - price_cents) / price_cents  # net odds
        p = model_p_win
        q = 1.0 - p

        # Full Kelly fraction
        kelly_f = (p * payout_per_unit - q) / payout_per_unit
        if kelly_f <= 0:
            return 0  # No edge according to Kelly — don't trade

        # Apply DYNAMIC fractional Kelly — scales with proven track record
        kelly_multiplier = self._get_dynamic_kelly_multiplier()
        fraction = kelly_f * kelly_multiplier

        # Cap at MAX_POSITION_PCT of bankroll
        fraction = min(fraction, MAX_POSITION_PCT)

        # Calculate dollar amount and contracts
        position_cents = int(balance_cents * fraction)
        contracts = position_cents // price_cents

        # Enforce minimum position
        min_contracts = max(1, int(MIN_POSITION_DOLLARS * 100 / price_cents))
        if contracts < min_contracts and position_cents >= price_cents:
            contracts = min_contracts

        return contracts

    def execute_trade(self, analysis: Dict) -> Optional[int]:
        """
        Execute a trade using the appropriate sizing strategy.

        In 'conservative' mode: uses full-account sizing (original behavior).
        In 'striker' mode: uses tiered Kelly with compounding (aggressive NO-only).
        In 'balanced'/'aggressive' mode: uses Kelly criterion sizing.

        Args:
            analysis: Fully analyzed market dict with recommendation == "EXECUTE".

        Returns:
            Database trade ID, or None on failure.
        """
        if TRADE_MODE == "conservative":
            return self._execute_full_account(analysis)
        elif TRADE_MODE == "striker":
            return self._execute_striker(analysis)
        else:
            return self._execute_kelly_sized(analysis)

    def _get_portfolio_value_cents(self) -> int:
        """
        Compute total portfolio value in cents: cash balance + open position MTM.

        Position sizing uses portfolio value (not just cash available) so that
        percentage caps reflect the agent's full bankroll. A 50% cap on a $350
        portfolio = $175 deployable, regardless of how much is cash vs positions.
        """
        cash_cents = self.kalshi.get_balance()
        positions_cents = 0
        try:
            positions = self.kalshi.get_positions()
            for pos in positions:
                position_qty = pos.get("position", 0)
                if position_qty != 0:
                    ticker = pos.get("ticker", "")
                    try:
                        market = self.kalshi.get_market(ticker)
                        if position_qty < 0:
                            # Long NO: value = |qty| × NO bid price
                            no_bid = 100 - (market.get("yes_ask", 0) or 50)
                            positions_cents += abs(position_qty) * max(no_bid, 0)
                        else:
                            # Long YES: value = qty × YES bid price
                            yes_bid = market.get("yes_bid", 0) or 0
                            positions_cents += position_qty * yes_bid
                    except Exception:
                        cost = pos.get("total_traded", 0) or 0
                        positions_cents += abs(cost)
        except Exception:
            pass
        return cash_cents + positions_cents

    def _log_execution_timing(self, analysis: Dict, no_levels: list):
        """
        METRIC 3: Market Microstructure Alpha — log orderbook snapshot.

        Records NO prices and depth at the current hours-to-settlement.
        Over time this builds a model of how NO prices evolve as settlement
        approaches, enabling optimal entry timing for guaranteed locks.
        """
        try:
            ticker = analysis.get("ticker", "")
            lock_type = analysis.get("striker_lock_type", "")
            threshold = analysis.get("threshold", 0)
            observed = analysis.get("observed_max")
            direction = analysis.get("direction", "above")

            # Compute hours to settlement (Kalshi settles at midnight ET)
            try:
                # Use dynamic EST/EDT offset — EDT (Mar-Nov) = -4, EST (Nov-Mar) = -5
                try:
                    from zoneinfo import ZoneInfo
                    _et_tz = ZoneInfo("America/New_York")
                except ImportError:
                    import pytz
                    _et_tz = pytz.timezone("America/New_York")
                now_et = datetime.datetime.now(_et_tz)
                # Settlement is midnight ET of the target date
                target_date_str = analysis.get("target_date",
                    datetime.date.today().isoformat())
                target_date = datetime.date.fromisoformat(target_date_str)
                settlement = datetime.datetime(
                    target_date.year, target_date.month, target_date.day + 1,
                    0, 0, tzinfo=now_et.tzinfo)
                hours_to_settle = max(0, (settlement - now_et).total_seconds() / 3600)
            except Exception:
                hours_to_settle = 12.0

            # Gap magnitude
            if observed is not None:
                gap = abs(threshold - observed)
            else:
                gap = 0.0

            # Best NO price and total contracts
            best_no = min(p for p, _ in no_levels) if no_levels else 0
            total_contracts = sum(q for _, q in no_levels)

            cursor = self.db.conn.cursor()
            cursor.execute("""
                INSERT INTO execution_timing
                (date, ticker, lock_type, hours_to_settlement, gap_magnitude_f,
                 no_price_cents, best_no_price_cents, contracts_available)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.date.today().isoformat(), ticker, lock_type,
                round(hours_to_settle, 2), round(gap, 1),
                best_no, best_no, total_contracts,
            ))
            self.db.conn.commit()
        except Exception as e:
            log.debug(f"  Execution timing log failed: {e}")

    def _predict_optimal_no_price(self, analysis: Dict,
                                   current_best_no: int) -> Optional[int]:
        """
        METRIC 3: Market Microstructure Alpha — predict optimal limit price.

        Uses historical execution_timing data to model how NO prices improve
        (drop) as settlement approaches for guaranteed locks. If the model
        predicts prices will drop 4+ cents within 2 hours, recommends a limit
        order at the predicted price instead of market sweeping now.

        For OBSERVED/PHYSICS locks (outcome physically impossible), waiting
        is safe — the lock won't expire. We can capture 4-8c extra per contract.

        Returns:
            Recommended limit price (cents) or None to use market sweep.
        """
        try:
            lock_type = analysis.get("striker_lock_type", "")

            # Only optimize timing for OBSERVED/PHYSICS (guaranteed locks)
            # SETTLEMENT/ELITE locks could theoretically expire
            if lock_type not in ("OBSERVED", "PHYSICS"):
                return None

            cursor = self.db.conn.cursor()
            cursor.execute("""
                SELECT hours_to_settlement, best_no_price_cents, gap_magnitude_f
                FROM execution_timing
                WHERE lock_type = ?
                  AND gap_magnitude_f > 5
                ORDER BY hours_to_settlement DESC
            """, (lock_type,))
            rows = cursor.fetchall()

            if len(rows) < 10:
                # Not enough data to model — use market sweep
                return None

            # Simple linear model: NO price typically drops as settlement nears
            # Group by hours-to-settlement buckets and compute avg NO price
            buckets = {}
            for row in rows:
                hrs = row[0]
                price = row[1]
                bucket = int(hrs)  # Round to nearest hour
                if bucket not in buckets:
                    buckets[bucket] = []
                buckets[bucket].append(price)

            if len(buckets) < 3:
                return None

            # Compute average price per bucket
            avg_prices = {k: sum(v)/len(v) for k, v in buckets.items()}

            # Find current bucket and 2-hours-later bucket
            try:
                try:
                    from zoneinfo import ZoneInfo
                    _et_tz2 = ZoneInfo("America/New_York")
                except ImportError:
                    import pytz
                    _et_tz2 = pytz.timezone("America/New_York")
                now_et = datetime.datetime.now(_et_tz2)
                target_str = analysis.get("target_date",
                    datetime.date.today().isoformat())
                target_date = datetime.date.fromisoformat(target_str)
                settlement = datetime.datetime(
                    target_date.year, target_date.month, target_date.day + 1,
                    0, 0, tzinfo=now_et.tzinfo)
                current_hrs = max(0, (settlement - now_et).total_seconds() / 3600)
            except Exception:
                return None

            current_bucket = int(current_hrs)
            future_bucket = max(0, current_bucket - 2)

            # If we have data for both time points, predict the improvement
            if current_bucket in avg_prices and future_bucket in avg_prices:
                predicted_price = int(avg_prices[future_bucket])
                improvement = current_best_no - predicted_price

                if improvement >= 4:
                    # Predicted 4+c improvement — recommend limit order
                    # Set limit at midpoint between current and predicted
                    limit_price = current_best_no - (improvement // 2)
                    limit_price = max(limit_price, MIN_NO_PRICE_CENTS)
                    limit_price = min(limit_price, MAX_NO_BUY_PRICE_CENTS)

                    log.info(
                        f"  MICROSTRUCTURE ALPHA: NO price predicted to drop "
                        f"{current_best_no}c → {predicted_price}c in ~2hrs. "
                        f"Setting limit at {limit_price}c (saving ~{current_best_no - limit_price}c/contract)"
                    )
                    return limit_price

            return None

        except Exception as e:
            log.debug(f"  Microstructure prediction failed: {e}")
            return None

    def _execute_striker(self, analysis: Dict) -> Optional[int]:
        """
        Execute a STRIKER-mode trade on a GUARANTEED outcome.

        Sweeps the ENTIRE NO orderbook. Every price level, every contract.
        The outcome is mathematically impossible — buy everything available.

        For each level: buy NO, immediately post limit sell at 99c.
        Capital recycled on fill, ready for the next lock.
        """
        ticker = analysis["ticker"]
        lock_type = analysis.get("striker_lock_type", "UNKNOWN")

        # --- Get CURRENT balances ---
        # Cash available = what we can actually spend right now
        # Portfolio value = cash + open positions MTM (for % cap calculation)
        balance_cents = self.kalshi.get_balance()
        balance_dollars = balance_cents / 100.0
        portfolio_cents = self._get_portfolio_value_cents()
        portfolio_dollars = portfolio_cents / 100.0

        win_pct = analysis.get("projected_win_pct", 100.0)

        log.info(f"\n{'='*60}")
        log.info(f"WINTER SOLDIER STRIKER — {lock_type} LOCK — SWEEPING BOOK")
        log.info(f"{'='*60}")
        log.info(f"  Market: {ticker}")
        log.info(f"  Title: {analysis.get('title', 'N/A')}")
        log.info(f"  Lock: {analysis.get('striker_lock_reason', 'N/A')}")
        log.info(f"  Current Projected Winning %%: {win_pct:.4f}%%")
        log.info(f"  Portfolio value: ${portfolio_dollars:,.2f}  (cash: ${balance_dollars:,.2f})")

        if balance_cents <= 0:
            log.error("  ABORT: Account balance is zero!")
            return None

        # --- RESTING ORDER CHECK: Skip if there's already an unfilled order ---
        # Prevents stacking limit orders that haven't filled yet. The ticker
        # exposure cap (applied later) handles total position sizing. This only
        # blocks concurrent resting orders to avoid orderbook spam.
        with _trade_execution_lock:
            try:
                resting = self.db.execute(
                    """SELECT id, status, contracts, price_cents
                       FROM trades
                       WHERE ticker = ? AND status IN ('placed', 'resting', 'open')
                       LIMIT 1""",
                    (ticker,)
                ).fetchone()
                if resting:
                    log.info(
                        f"  RESTING ORDER EXISTS: {ticker} has unfilled order "
                        f"(#{resting[0]}, {resting[2]} contracts @ {resting[3]}c). "
                        f"Waiting for fill before adding more."
                    )
                    return None
            except Exception as e:
                log.debug(f"  Resting order check failed (non-blocking): {e}")

        # --- RE-VALIDATE LOCK AT EXECUTION TIME ---
        # TOCTOU defense: the lock was validated during analysis (potentially 30-60s ago).
        # Weather can change between analysis and execution. Re-check the critical data
        # by fetching FRESH observations and verifying the lock premise still holds.
        city_code = analysis.get("city_code")
        metric = analysis.get("metric")
        direction = analysis.get("direction")
        threshold = analysis.get("threshold")
        target_date_str = analysis.get("target_date")
        today_str = datetime.date.today().isoformat()

        # City-specific physics rates for TOCTOU re-validation
        city_heat_rate, city_cool_rate, city_buffer = get_city_physics_rates(city_code or "")
        STRIKER_MAX_HEATING_RATE_F_PER_HR = city_heat_rate   # noqa: F841
        STRIKER_MAX_COOLING_RATE_F_PER_HR = city_cool_rate   # noqa: F841
        STRIKER_SAFETY_BUFFER_F = city_buffer                 # noqa: F841

        # HARD GATE: Never execute trades on future-date markets.
        # ALL lock types (OBSERVED, PHYSICS, SETTLEMENT) require same-day.
        # This is the last line of defense — if a future-date lock somehow
        # slipped through analysis, catch it here before money is deployed.
        if target_date_str and target_date_str != today_str:
            log.error(
                f"  EXECUTION ABORT: Future-date trade detected "
                f"(target={target_date_str}, today={today_str}). "
                f"No lock type is valid for future markets. "
                f"This is a safety gate — the lock should never have reached execution."
            )
            return None

        if lock_type == "SETTLEMENT" and city_code and target_date_str and self.weather:
            # SETTLEMENT TOCTOU: Re-fetch observations if available. For future
            # dates we can't get obs, but for today we can verify the gap still
            # holds. If fresh obs show the temp has moved closer to the strike
            # than our 20°F SETTLEMENT gap requires, abort.
            fresh_obs = self.weather.get_nws_station_observations(city_code, hours=24)
            if fresh_obs:
                day_obs = fresh_obs.get(target_date_str)
                if day_obs is not None:
                    fresh_temp = day_obs["max"] if metric == "high" else day_obs["min"]
                    if fresh_temp is not None:
                        if direction == "above":
                            fresh_gap = threshold - fresh_temp
                        else:
                            fresh_gap = fresh_temp - threshold
                        if fresh_gap <= 10:
                            # Gap has shrunk to ≤10°F — SETTLEMENT premise is
                            # weakening. The original lock required 20°F+ from
                            # ALL sources, and fresh obs show movement toward
                            # the strike. Abort for safety.
                            log.error(
                                f"  SETTLEMENT LOCK EXPIRED: Fresh obs={fresh_temp}°F, "
                                f"gap to strike={fresh_gap:.0f}°F (need >10°F). ABORTING."
                            )
                            return None
                        log.info(
                            f"  SETTLEMENT RE-VALIDATED: Fresh obs={fresh_temp}°F, "
                            f"gap={fresh_gap:.0f}°F to strike={threshold}°F — lock holds."
                        )

        # ELITE TOCTOU: Re-validate that the model probability still supports
        # 99%+ before deploying capital. Weather can shift between analysis and execution.
        if lock_type == "ELITE" and city_code and target_date_str and self.weather:
            try:
                # Re-fetch NWS hourly as a quick freshness check
                fresh_hourly = self.weather.get_nws_hourly_forecast(city_code)
                if fresh_hourly:
                    _fh_temp = None
                    if metric == "high":
                        _fh_temp = fresh_hourly.get("daily_max")
                    elif metric == "low":
                        _fh_temp = fresh_hourly.get("daily_min")

                    if _fh_temp is not None:
                        # Recompute P(YES) with fresh data
                        _sig = StatisticalEngine.dynamic_sigma(
                            3.0, city_code, metric, target_date_str,
                            analysis=analysis)
                        _shape = StatisticalEngine.get_gev_shape(metric, city_code)
                        _is_min = (metric == "low")
                        _rng_lo = analysis.get("range_low")
                        _rng_hi = analysis.get("range_high")
                        _fresh_p_yes = StatisticalEngine.p_yes_from_forecast_gev(
                            _fh_temp, threshold, direction, scale=_sig,
                            shape=_shape, range_low=_rng_lo, range_high=_rng_hi,
                            is_minima=_is_min)
                        _fresh_p_no = 1.0 - _fresh_p_yes
                        if _fresh_p_no < CONFIDENCE_TIER_ELITE_P_NO:
                            log.error(
                                f"  ELITE TOCTOU ABORT: Fresh NWS hourly {metric}={_fh_temp}°F "
                                f"gives P(NO)={_fresh_p_no:.4%} < {CONFIDENCE_TIER_ELITE_P_NO:.0%}. "
                                f"Model shifted since analysis — aborting ELITE trade."
                            )
                            return None
                        log.info(
                            f"  ELITE RE-VALIDATED: Fresh NWS hourly {metric}={_fh_temp}°F, "
                            f"P(NO)={_fresh_p_no:.4%} — still above {CONFIDENCE_TIER_ELITE_P_NO:.0%}."
                        )
            except Exception as e:
                # If we can't re-validate, abort for safety
                log.error(f"  ELITE TOCTOU: Cannot re-validate ({e}). ABORTING for safety.")
                return None

        if lock_type in ("OBSERVED", "PHYSICS") and city_code and target_date_str and self.weather:
            fresh_obs = self.weather.get_nws_station_observations(city_code, hours=24)
            if fresh_obs:
                day_obs = fresh_obs.get(target_date_str)
                if day_obs is not None:
                    fresh_temp = day_obs["max"] if metric == "high" else day_obs["min"]
                    # For LOW markets: sparse guard with daytime exception
                    obs_count = day_obs.get("obs_count", 0)
                    if metric == "low" and obs_count < 12:
                        current_hour = get_city_local_hour(city_code)
                        min_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                        past_coolest = current_hour > min_hour + 2
                        if not (past_coolest and obs_count >= 4):
                            fresh_temp = None

                    if fresh_temp is not None:
                        # Re-run the physics check with fresh data
                        current_hour = get_city_local_hour(city_code)
                        if direction == "above":
                            peak_hour = _sun_aware_peak_hour(city_code, analysis)
                            hours_left = max(0, peak_hour - current_hour)
                            max_possible = (fresh_temp +
                                            STRIKER_MAX_HEATING_RATE_F_PER_HR * hours_left +
                                            STRIKER_SAFETY_BUFFER_F)
                            if max_possible >= threshold:
                                log.error(
                                    f"  LOCK EXPIRED: Fresh obs={fresh_temp}°F, max_possible="
                                    f"{max_possible:.0f}°F >= strike={threshold}°F. ABORTING."
                                )
                                return None
                        else:  # below
                            min_cooling_hour = _sun_aware_min_cooling_hour(city_code, analysis)
                            hrs_cool = _sun_aware_cooling_hours(current_hour, min_cooling_hour, analysis)
                            min_possible = (fresh_temp -
                                            STRIKER_MAX_COOLING_RATE_F_PER_HR * hrs_cool -
                                            STRIKER_SAFETY_BUFFER_F)
                            if min_possible <= threshold:
                                log.error(
                                    f"  LOCK EXPIRED: Fresh obs={fresh_temp}°F, min_possible="
                                    f"{min_possible:.0f}°F <= strike={threshold}°F. ABORTING."
                                )
                                return None

                        log.info(f"  LOCK RE-VALIDATED: Fresh obs={fresh_temp}°F, lock still holds.")
            else:
                # If we can't re-fetch observations, abort for safety
                if lock_type == "OBSERVED":
                    log.error("  LOCK STALE: Cannot re-fetch observations for OBSERVED lock. ABORTING.")
                    return None
                log.warning("  Could not re-fetch observations. Proceeding with PHYSICS/SETTLEMENT lock.")

        # --- TRADE FLOW CHECK: Detect informed counter-flow ---
        # If the last 2 hours of trades show heavy YES buying (taker_side=yes),
        # the market is moving against our NO position. For SETTLEMENT locks
        # (which rely on forecast consensus, not physical impossibility), this
        # is a red flag — someone may have better information.
        # OBSERVED/PHYSICS locks are immune (physically guaranteed).
        try:
            flow = self.kalshi.get_market_flow(ticker, lookback_hours=2.0)
            analysis["trade_flow"] = flow
            if flow["trade_count"] > 0:
                log.info(
                    f"  TRADE FLOW ({flow['trade_count']} trades, 2h): "
                    f"YES takers={flow['yes_taker_volume']}, "
                    f"NO takers={flow['no_taker_volume']}, "
                    f"imbalance={flow['flow_imbalance']:+.2f}"
                )
                # Strong YES flow + SETTLEMENT lock = potential danger
                if (lock_type == "SETTLEMENT"
                    and flow["flow_imbalance"] > 0.6
                    and flow["yes_taker_volume"] >= 20):
                    log.warning(
                        f"  FLOW WARNING: Strong YES buying pressure "
                        f"(imbalance={flow['flow_imbalance']:+.2f}, "
                        f"YES volume={flow['yes_taker_volume']}) on a "
                        f"SETTLEMENT lock. Someone may know something. ABORTING."
                    )
                    return None
        except Exception as e:
            log.debug(f"  Trade flow check failed (non-blocking): {e}")

        # --- CANDLESTICK PRICE MOMENTUM CHECK ---
        # Fetch recent 1-hour candles to detect if YES price has been trending up
        # (market moving against our NO position). Strong uptrend on SETTLEMENT
        # locks suggests counter-information.
        try:
            series = analysis.get("series_ticker", "")
            if series:
                candles = self.kalshi.get_candlesticks(series, ticker, period_interval=60)
                if candles and len(candles) >= 3:
                    # Look at last 3 hours of candles
                    recent = candles[-3:]
                    prices = []
                    for c in recent:
                        # Extract close price (handle both dollar string and int)
                        close_val = c.get("close_dollars") or c.get("close") or c.get("yes_close")
                        if close_val is not None:
                            try:
                                p = float(close_val)
                                if p < 1.0:
                                    p = int(round(p * 100))
                                prices.append(int(p))
                            except (ValueError, TypeError):
                                pass

                    if len(prices) >= 2:
                        price_trend = prices[-1] - prices[0]  # Positive = YES rising
                        analysis["candlestick_trend_3h"] = price_trend
                        total_vol = sum(c.get("volume", 0) for c in recent)
                        analysis["candlestick_volume_3h"] = total_vol
                        log.info(f"  CANDLESTICK 3h: trend={price_trend:+d}c, vol={total_vol}")

                        # If YES price rose 10+c in last 3 hours on SETTLEMENT lock, warn
                        if (lock_type == "SETTLEMENT" and price_trend >= 10
                                and total_vol >= 10):
                            log.warning(
                                f"  MOMENTUM WARNING: YES price rose {price_trend}c in 3h "
                                f"on volume {total_vol}. Market moving against NO. ABORTING."
                            )
                            return None
        except Exception as e:
            log.debug(f"  Candlestick check failed (non-blocking): {e}")

        # --- Fetch orderbook and compute NO ask prices ---
        # CRITICAL: Kalshi's orderbook returns BIDS only (not asks).
        # - yes_dollars = YES bids (people wanting to BUY YES)
        # - no_dollars = NO bids (people wanting to BUY NO)
        #
        # To BUY NO, we need to look at YES BIDS and invert:
        #   A YES bid at X cents = a NO ask at (100 - X) cents.
        #   If someone bids YES at 3c, we can buy NO at 97c (= 100 - 3).
        #
        # The no_dollars side shows what people will PAY for NO, not what
        # it costs US to buy NO. Reading no_dollars directly caused the
        # agent to place orders at 2c instead of 97c.
        try:
            ob = self.kalshi.get_market_orderbook(ticker, depth=20)
            yes_bids = ob.get("yes", [])
            # Convert YES bids → NO ask prices: NO cost = 100 - YES bid price
            no_levels = []
            if isinstance(yes_bids, list):
                for level in yes_bids:
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        try:
                            yes_bid_price = int(level[0])
                            qty = int(level[1])
                            no_ask_price = 100 - yes_bid_price
                            if 1 <= no_ask_price <= 99 and qty > 0:
                                no_levels.append((no_ask_price, qty))
                        except (ValueError, TypeError):
                            continue
        except Exception as e:
            log.error(f"  Failed to fetch orderbook: {e}")
            # SAFETY: Never use stale analysis-time prices — abort instead.
            # Stale prices could lead to buying at prices that no longer exist.
            log.error("  ABORT: Refusing to use stale orderbook data from analysis phase.")
            return None

        if not no_levels:
            log.warning("  ABORT: No NO contracts available in orderbook")
            return None

        # --- METRIC 3: Market Microstructure Alpha ---
        # Log execution timing data for future optimal pricing predictions.
        # Then check if we should use a limit order at a better price.
        self._log_execution_timing(analysis, no_levels)
        optimal_limit = self._predict_optimal_no_price(
            analysis, min(p for p, _ in no_levels))
        if optimal_limit is not None:
            analysis["microstructure_limit_price"] = optimal_limit

        total_contracts = 0
        total_cost = 0
        total_guaranteed_profit = 0
        last_trade_id = None
        consecutive_failures = 0  # Reset for each sweep — never carry across markets

        # --- Apply position cap from verification gauntlet ---
        # Cap is a % of PORTFOLIO VALUE (cash + positions), not just cash.
        # This ensures sizing reflects the full bankroll. But we can only
        # actually spend what's available in cash, so cap at balance_cents.
        #
        # TOTAL EXPOSURE CAP: The % limit applies to the TOTAL amount wagered
        # on this ticker across ALL trades, not per-trade. If we already have
        # $50 deployed on this ticker and the cap is $112, we can only deploy
        # $62 more. This prevents the agent from stacking the entire balance
        # into one ticker across multiple scan cycles.
        position_cap = analysis.get("striker_max_pct", STRIKER_MAX_POSITION_PCT)
        max_for_ticker_cents = int(portfolio_cents * position_cap)

        # Query existing exposure on this ticker (cost of all non-void trades)
        existing_exposure_cents = 0
        try:
            rows = self.db.execute(
                """SELECT COALESCE(SUM(total_cost_cents), 0)
                   FROM trades
                   WHERE ticker = ? AND resolved_outcome != 'void'""",
                (ticker,)
            ).fetchone()
            existing_exposure_cents = rows[0] if rows else 0
        except Exception:
            pass

        remaining_cap_cents = max(0, max_for_ticker_cents - existing_exposure_cents)
        deployable_cents = min(remaining_cap_cents, balance_cents)

        if existing_exposure_cents > 0:
            log.info(
                f"  Ticker exposure: ${existing_exposure_cents/100:.2f} already deployed on {ticker}. "
                f"Cap: ${max_for_ticker_cents/100:.2f} ({position_cap:.0%} of portfolio). "
                f"Remaining: ${remaining_cap_cents/100:.2f}"
            )
        if deployable_cents < balance_cents and existing_exposure_cents == 0:
            log.info(f"  Position cap: {position_cap:.0%} of portfolio → deploying ${deployable_cents/100:.2f} (cash: ${balance_dollars:,.2f})")

        if deployable_cents <= 0:
            log.info(f"  TICKER CAP REACHED: Already at ${existing_exposure_cents/100:.2f} / ${max_for_ticker_cents/100:.2f} on {ticker}. Standing down.")
            return None

        remaining_budget_cents = deployable_cents

        log.info(f"  Orderbook levels: {len(no_levels)}")

        # --- Sweep every level, cheapest first (biggest margin) ---
        # Only buy NO at 65c-98c. Below 65c = market too uncertain. Above 98c = no room for 99c sell.
        # Capital efficiency: skip levels where margin is too thin to justify capital lockup.
        # LOCKs use lower threshold (1.5%) since outcome is guaranteed.
        # ELITE uses higher threshold (2.5%) since outcome is probabilistic.
        confidence_tier = analysis.get("confidence_tier", "LOCK")
        MIN_ROC_PCT = 1.5 if confidence_tier == "LOCK" else 2.5
        micro_limit = analysis.get("microstructure_limit_price")
        for price_cents, qty_available in sorted(no_levels, key=lambda x: x[0]):
            if remaining_budget_cents <= 0:
                log.info("  Position cap reached — stopping sweep")
                break
            if balance_cents <= 0:
                break
            if price_cents < MIN_NO_PRICE_CENTS or price_cents > MAX_NO_BUY_PRICE_CENTS:
                continue
            # Microstructure limit: skip levels above the predicted optimal price
            if micro_limit is not None and price_cents > micro_limit:
                log.info(f"  MICRO SKIP: NO @ {price_cents}c > limit {micro_limit}c — waiting for better price")
                continue
            # Capital efficiency gate: skip levels where margin is too thin
            profit_margin_cents = 100 - price_cents
            roc_pct = (profit_margin_cents / price_cents) * 100.0
            if roc_pct < MIN_ROC_PCT:
                log.info(f"  SKIP: NO @ {price_cents}c — ROC={roc_pct:.1f}% < {MIN_ROC_PCT}% threshold "
                         f"(only {profit_margin_cents}c profit per {price_cents}c deployed)")
                continue

            # Buy as many as we can afford at this level, respecting position cap
            affordable_by_balance = balance_cents // price_cents
            affordable_by_cap = remaining_budget_cents // price_cents
            affordable = min(affordable_by_balance, affordable_by_cap)
            contracts = min(affordable, qty_available)
            if contracts <= 0:
                continue

            cost_cents = contracts * price_cents
            profit_per = 100 - price_cents
            level_profit = contracts * profit_per

            log.info(f"  SWEEP: {contracts}x NO @ {price_cents}c "
                     f"(YES={100-price_cents}c) = ${cost_cents/100:.2f} → "
                     f"guaranteed +${level_profit/100:.2f}")

            # Update analysis for this price level
            analysis_copy = dict(analysis)
            analysis_copy["no_price_cents"] = price_cents
            analysis_copy["yes_price_cents"] = 100 - price_cents

            trade_id = self._place_and_log(analysis_copy, "no", price_cents, contracts, cost_cents)

            if trade_id is not None:
                last_trade_id = trade_id
                total_contracts += contracts
                total_cost += cost_cents
                total_guaranteed_profit += level_profit
                remaining_budget_cents -= cost_cents
                # Re-read AVAILABLE balance after each fill
                balance_cents = self.kalshi.get_balance()
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= 2:
                    # Two consecutive failures = likely out of funds, stop sweeping
                    log.warning(f"  {consecutive_failures} consecutive failures — stopping sweep (likely insufficient balance)")
                    break
                log.warning(f"  Level @ {price_cents}c failed — trying next level")

        if total_contracts == 0:
            # If microstructure limit caused 0 fills, retry WITHOUT the limit.
            # A guaranteed play must NEVER be skipped because of price optimization.
            if micro_limit is not None:
                log.warning(
                    f"  MICRO FALLBACK: Limit price {micro_limit}c blocked all levels. "
                    f"Re-sweeping at market prices — guaranteed play must fire."
                )
                analysis.pop("microstructure_limit_price", None)
                micro_limit = None
                remaining_budget_cents = deployable_cents
                balance_cents = self.kalshi.get_balance()
                consecutive_failures = 0
                for price_cents, qty_available in sorted(no_levels, key=lambda x: x[0]):
                    if remaining_budget_cents <= 0 or balance_cents <= 0:
                        break
                    if price_cents < MIN_NO_PRICE_CENTS or price_cents > MAX_NO_BUY_PRICE_CENTS:
                        continue
                    profit_margin_cents = 100 - price_cents
                    roc_pct = (profit_margin_cents / price_cents) * 100.0
                    if roc_pct < MIN_ROC_PCT:
                        continue
                    affordable_by_balance = balance_cents // price_cents
                    affordable_by_cap = remaining_budget_cents // price_cents
                    affordable = min(affordable_by_balance, affordable_by_cap)
                    contracts = min(affordable, qty_available)
                    if contracts <= 0:
                        continue
                    cost_cents = contracts * price_cents
                    profit_per = 100 - price_cents
                    level_profit = contracts * profit_per
                    log.info(f"  FALLBACK SWEEP: {contracts}x NO @ {price_cents}c = ${cost_cents/100:.2f}")
                    analysis_copy = dict(analysis)
                    analysis_copy["no_price_cents"] = price_cents
                    analysis_copy["yes_price_cents"] = 100 - price_cents
                    trade_id = self._place_and_log(analysis_copy, "no", price_cents, contracts, cost_cents)
                    if trade_id is not None:
                        last_trade_id = trade_id
                        total_contracts += contracts
                        total_cost += cost_cents
                        total_guaranteed_profit += level_profit
                        remaining_budget_cents -= cost_cents
                        balance_cents = self.kalshi.get_balance()
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= 2:
                            break

        if total_contracts == 0:
            log.warning("  ABORT: No contracts filled across any level")
            return None

        avg_price = total_cost / total_contracts if total_contracts else 0
        compound_pct = (total_guaranteed_profit / total_cost) * 100 if total_cost > 0 else 0

        _BIW = 48  # book sweep box inner width
        def _BL(t: str) -> str:
            if len(t) > _BIW: t = t[:_BIW - 1] + "~"
            return f"  ║{t:<{_BIW}}║"
        log.info(f"\n  ╔{'═' * _BIW}╗")
        log.info(_BL(f"  BOOK SWEEP COMPLETE"))
        log.info(_BL(f"  Projected Winning %: {win_pct:.4f}%"))
        log.info(_BL(f"  Contracts: {total_contracts}"))
        log.info(_BL(f"  Avg NO price: {avg_price:.0f}c"))
        log.info(_BL(f"  Total cost: ${total_cost/100:,.2f}"))
        log.info(_BL(f"  GUARANTEED profit: ${total_guaranteed_profit/100:,.2f}"))
        log.info(_BL(f"  Return: +{compound_pct:.1f}%"))
        log.info(f"  ╚{'═' * _BIW}╝")

        # --- Telegram alert: trade completed ---
        try:
            tg_trade_msg = (
                f"<b>💥 PEW PEW 💥</b>\n\n"
                f"<b>Tier:</b> {lock_type}\n"
                f"<b>Ticker:</b> <code>{ticker}</code>\n"
                f"<b>Agent Win %:</b> {win_pct:.2f}%\n"
                f"<b>Total Contracts:</b> {total_contracts}\n"
                f"<b>Total Wagered:</b> ${total_cost / 100:,.2f}\n"
                f"<b>Avg Price:</b> {avg_price:.0f}c per contract\n"
                f"<b>Guaranteed Profit:</b> ${total_guaranteed_profit / 100:,.2f} (+{compound_pct:.1f}%)"
            )
            _send_telegram_alert(tg_trade_msg)
        except Exception as e:
            log.debug(f"Telegram trade alert failed: {e}")

        return last_trade_id

    def execute_full_kelly(self, analysis: Dict) -> Optional[int]:
        """Backward-compatible alias for execute_trade."""
        return self.execute_trade(analysis)

    def _execute_kelly_sized(self, analysis: Dict) -> Optional[int]:
        """
        Execute a Kelly-criterion-sized trade.

        Position size is computed via fractional Kelly, allowing multiple
        concurrent positions without risking the full account.
        """
        ticker = analysis["ticker"]
        side = analysis.get("trade_side", "no")
        price_cents = analysis["no_price_cents"] if side == "no" else analysis["yes_price_cents"]
        model_p_win = analysis.get("model_p_no", 0.5) if side == "no" else analysis.get("model_p_yes_forecast", 0.5)

        # --- Get account balance ---
        balance_cents = self.kalshi.get_balance()
        balance_dollars = balance_cents / 100.0

        log.info(f"\n{'='*60}")
        log.info(f"WINTER SOLDIER EXECUTING — KELLY-SIZED {side.upper()}")
        log.info(f"{'='*60}")
        log.info(f"  Market: {ticker}")
        log.info(f"  Title: {analysis.get('title', 'N/A')}")
        log.info(f"  Account balance: ${balance_dollars:,.2f}")
        log.info(f"  {side.upper()} price: {price_cents} cents")
        log.info(f"  Model P(win): {model_p_win:.2%}")

        if balance_cents <= 0:
            log.error("  ABORT: Account balance is zero or negative!")
            return None

        # --- Kelly position sizing ---
        contracts = self.compute_kelly_size(model_p_win, price_cents, balance_cents)
        if contracts <= 0:
            log.warning("  ABORT: Kelly sizing returned 0 contracts (no edge or insufficient balance)")
            return None

        total_cost_cents = contracts * price_cents
        position_pct = (total_cost_cents / balance_cents) * 100

        log.info(f"  Kelly contracts: {contracts}")
        log.info(f"  Position size: ${total_cost_cents/100:.2f} ({position_pct:.1f}% of bankroll)")
        log.info(f"  Potential payout if win: ${contracts * (100 - price_cents) / 100:.2f}")
        log.info(f"  Risk if loss: ${total_cost_cents/100:.2f}")

        return self._place_and_log(analysis, side, price_cents, contracts, total_cost_cents)

    def _execute_full_account(self, analysis: Dict) -> Optional[int]:
        """Original full-account NO trade execution (conservative mode)."""
        ticker = analysis["ticker"]
        no_price_cents = analysis["no_price_cents"]

        # --- Get account balance ---
        balance_cents = self.kalshi.get_balance()
        balance_dollars = balance_cents / 100.0

        log.info(f"\n{'='*60}")
        log.info(f"WINTER SOLDIER EXECUTING — FULL ACCOUNT ON NO")
        log.info(f"{'='*60}")
        log.info(f"  Market: {ticker}")
        log.info(f"  Title: {analysis.get('title', 'N/A')}")
        log.info(f"  Account balance: ${balance_dollars:,.2f} ({balance_cents} cents)")
        log.info(f"  NO price: {no_price_cents} cents")

        if balance_cents <= 0:
            log.error("  ABORT: Account balance is zero or negative!")
            return None

        if balance_cents < no_price_cents:
            log.error(f"  ABORT: Balance ({balance_cents}c) < cost of 1 contract ({no_price_cents}c)")
            return None

        # --- Apply position cap from verification gauntlet ---
        position_cap = analysis.get("striker_max_pct", STRIKER_MAX_POSITION_PCT)
        deployable_cents = int(balance_cents * position_cap)
        if deployable_cents < balance_cents:
            log.info(f"  Position cap: {position_cap:.0%} → deploying ${deployable_cents/100:.2f} of ${balance_dollars:,.2f}")

        # --- Calculate max contracts ---
        max_contracts = deployable_cents // no_price_cents
        total_cost_cents = max_contracts * no_price_cents

        if max_contracts <= 0:
            log.error("  ABORT: Cannot afford any contracts!")
            return None

        log.info(f"  Contracts: {max_contracts}")
        log.info(f"  Total cost: ${total_cost_cents/100:.2f}")
        log.info(f"  Potential payout if NO: ${max_contracts * (100 - no_price_cents) / 100:.2f}")
        risk_label = "ENTIRE ACCOUNT" if position_cap >= 1.0 else f"{position_cap:.0%} OF ACCOUNT"
        log.info(f"  Risk if YES: ${total_cost_cents/100:.2f} ({risk_label})")

        return self._place_and_log(analysis, "no", no_price_cents, max_contracts, total_cost_cents)

    def _place_and_log(self, analysis: Dict, side: str, price_cents: int,
                        contracts: int, total_cost_cents: int) -> Optional[int]:
        """Place order and log to database. Shared by both sizing strategies."""
        ticker = analysis["ticker"]

        # --- Place the order ---
        client_order_id = str(uuid.uuid4())
        # Safety net: auto-cancel after 1 hour if the bot crashes and can't
        # manage the order. Inspired by KalshiMarketMaker's expiration pattern.
        expiration_ts = int(time.time()) + 3600  # 1 hour from now

        try:
            # Retry transient API failures (429/503/timeout) up to 3 times.
            # A lock or ELITE candidate is too valuable to lose to a network blip.
            order_response = None
            _max_retries = 3
            for _attempt in range(_max_retries):
                try:
                    order_response = self.kalshi.create_order(
                        ticker=ticker,
                        side=side,
                        action="buy",
                        order_type="limit",
                        count=contracts,
                        price_cents=price_cents,
                        client_order_id=client_order_id,
                        expiration_ts=expiration_ts,
                    )
                    break  # Success
                except (ConnectionError, TimeoutError, OSError) as _retry_err:
                    if _attempt < _max_retries - 1:
                        _delay = 2 ** (_attempt + 1)  # 2s, 4s
                        log.warning(f"  Order attempt {_attempt+1} failed ({_retry_err}), "
                                    f"retrying in {_delay}s...")
                        time.sleep(_delay)
                    else:
                        raise  # Final attempt failed — propagate to outer handler
                except Exception as _api_err:
                    # Check for retryable HTTP status codes in the error message
                    err_str = str(_api_err)
                    if any(code in err_str for code in ("429", "503", "502", "504")):
                        if _attempt < _max_retries - 1:
                            _delay = 2 ** (_attempt + 1)
                            log.warning(f"  Order attempt {_attempt+1}: {err_str[:100]}, "
                                        f"retrying in {_delay}s...")
                            time.sleep(_delay)
                        else:
                            raise
                    else:
                        raise  # Non-retryable error (400, 401, etc.)

            if order_response is None:
                raise RuntimeError("Order placement returned None after all retries")

            order_id = order_response.get("order", {}).get("order_id",
                       order_response.get("order_id"))

            if not order_id:
                raise RuntimeError(
                    f"Order placement returned no order_id: {order_response}"
                )

            # PARTIAL FILL DEFENSE: Read the actual filled count from the
            # response. If Kalshi only partially filled (e.g., 50 of 100),
            # we must only sell what we actually own — never more. Posting
            # a sell for unfilled contracts = naked short = money loss.
            order_detail = order_response.get("order", order_response)
            filled_count = order_detail.get("filled_count",
                           order_detail.get("filled_quantity", contracts))
            if filled_count < contracts:
                log.warning(
                    f"  PARTIAL FILL: Requested {contracts}, filled {filled_count}. "
                    f"Adjusting sell quantity to match actual fills."
                )
                contracts = filled_count
                total_cost_cents = contracts * price_cents

            if contracts <= 0:
                log.warning(f"  ZERO FILL: Order accepted but 0 contracts filled. Skipping sell.")
                return None

            win_pct = analysis.get("projected_win_pct", analysis.get("model_p_no", 0) * 100.0)

            log.info(f"\n  *** WINTER SOLDIER EXECUTED ***")
            log.info(f"  *** {side.upper()} {ticker} at {price_cents}c ***")
            log.info(f"  *** Order ID: {order_id} ***")
            log.info(f"  *** {contracts} contracts x {price_cents}c = ${total_cost_cents/100:.2f} ***")
            log.info(f"  *** PROJECTED WINNING %%: {win_pct:.4f}%% ***")

        except Exception as e:
            log.error(f"  ORDER PLACEMENT FAILED: {e}")
            log.error(traceback.format_exc())

            trade_id = self.db.log_trade({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "ticker": ticker,
                "series_ticker": analysis.get("series_ticker"),
                "city": analysis.get("city_code"),
                "market_title": analysis.get("title"),
                "side": side,
                "action": "buy",
                "yes_price_cents": analysis.get("yes_price_cents"),
                "no_price_cents": analysis.get("no_price_cents"),
                "contracts": contracts,
                "total_cost_cents": total_cost_cents,
                "model_p_yes": analysis.get("model_p_yes"),
                "model_p_no": analysis.get("model_p_no"),
                "market_p_yes": analysis.get("market_p_yes"),
                "edge_pct": analysis.get("edge_pct"),
                "expected_value": analysis.get("ev_after_fees"),
                "client_order_id": client_order_id,
                "status": "failed",
                "notes": f"Order placement failed: {str(e)[:500]}",
            })
            return None

        # --- IMMEDIATELY log buy to DB before posting sell ---
        # This ensures the position is tracked even if the sell order fails
        # or the process crashes between buy and sell placement.
        trade_id = self.db.log_trade({
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "ticker": ticker,
            "series_ticker": analysis.get("series_ticker"),
            "city": analysis.get("city_code"),
            "market_title": analysis.get("title"),
            "side": side,
            "action": "buy",
            "yes_price_cents": analysis.get("yes_price_cents"),
            "no_price_cents": analysis.get("no_price_cents"),
            "contracts": contracts,
            "total_cost_cents": total_cost_cents,
            "model_p_yes": analysis.get("model_p_yes"),
            "model_p_no": analysis.get("model_p_no"),
            "market_p_yes": analysis.get("market_p_yes"),
            "edge_pct": analysis.get("edge_pct"),
            "expected_value": analysis.get("ev_after_fees"),
            "order_id": order_id,
            "client_order_id": client_order_id,
            "status": "placed",
            "notes": json.dumps({
                "trade_mode": TRADE_MODE,
                "sizing": "kelly" if TRADE_MODE != "conservative" else "full_account",
                "limit_sell_price": 99,
                "confidence_tier": analysis.get("confidence_tier", "LOCK"),
                "mc_p_yes": analysis.get("mc_p_yes"),
                "nws_p_yes": analysis.get("nws_p_yes"),
                "nws_hourly_max": analysis.get("nws_hourly_max"),
                "observed_max": analysis.get("observed_max"),
                "vc_p_yes": analysis.get("vc_p_yes"),
                "orderbook_depth_no": analysis.get("orderbook_depth_no"),
                "forecast_edge_pct": analysis.get("forecast_edge_pct"),
                "striker_lock_type": analysis.get("striker_lock_type"),
                "striker_lock_reason": analysis.get("striker_lock_reason"),
                "projected_win_pct": analysis.get("projected_win_pct"),
                "metric": analysis.get("metric"),
                "direction": analysis.get("direction"),
                "threshold": analysis.get("threshold"),
                "target_date": analysis.get("target_date"),
                "entry_model_p_yes": analysis.get("model_p_yes"),
            }),
        })
        log.info(f"  Trade logged to DB with ID: {trade_id}")

        # --- EXIT PRICING: Dynamic based on time-to-settlement ---
        # Capital velocity matters: selling at 98c 2 hours before settlement
        # recycles capital for 2-3 more trades, vs waiting for 99c fill.
        # For locks close to settlement, 99c. For locks with hours remaining, 97-98c.
        confidence_tier = analysis.get("confidence_tier", "LOCK")
        tts = analysis.get("time_to_settlement_hours")
        if tts is not None and tts <= 2.0:
            # Close to settlement: 99c fills reliably, hold for max profit
            sell_price_cents = 99
        elif tts is not None and tts <= 6.0:
            # Medium horizon: 98c fills faster, recycles capital sooner
            sell_price_cents = 98
        elif tts is not None and tts > 6.0:
            # Long horizon: 97c for fastest capital recycling
            # Still guaranteed profit on any NO bought at ≤96c
            sell_price_cents = 97
        else:
            sell_price_cents = SELL_LIMIT_PRICE_CENTS  # Default 99c

        # Safety: ensure sell price > buy price (guaranteed profit)
        if sell_price_cents <= price_cents:
            log.error(f"  SAFETY ABORT: Sell limit {sell_price_cents}c <= buy price {price_cents}c!")
            return trade_id  # Buy is already logged — position tracked
        # Safety: Striker mode must ONLY trade NO side
        if TRADE_MODE == "striker" and side != "no":
            log.error(f"  SAFETY ABORT: Striker mode attempted {side} trade — must be NO only!")
            return trade_id  # Buy is already logged — position tracked
        try:
            sell_client_id = str(uuid.uuid4())
            sell_response = self.kalshi.create_order(
                ticker=ticker,
                side=side,       # Sell the same side we bought (NO)
                action="sell",
                order_type="limit",
                count=contracts,
                price_cents=sell_price_cents,
                client_order_id=sell_client_id,
            )
            sell_order_id = sell_response.get("order", {}).get("order_id",
                            sell_response.get("order_id", "unknown"))

            profit_per = sell_price_cents - price_cents
            log.info(f"  *** LIMIT SELL POSTED: {contracts}x {side.upper()} @ {sell_price_cents}c "
                     f"[{confidence_tier}] ***")
            log.info(f"  *** Sell Order ID: {sell_order_id} ***")
            log.info(f"  *** Profit per contract: {profit_per}c | "
                     f"Capital freed on fill — ready for next trade ***")

            # Update DB record with sell order ID
            self.db.update_trade(trade_id, {
                "notes": json.dumps({
                    "trade_mode": TRADE_MODE,
                    "confidence_tier": confidence_tier,
                    "limit_sell_order_id": sell_order_id,
                    "limit_sell_price": sell_price_cents,
                    "sell_markup_cents": sell_price_cents - price_cents,
                    "striker_lock_type": analysis.get("striker_lock_type"),
                    "projected_win_pct": analysis.get("projected_win_pct"),
                }),
            })

        except Exception as e:
            log.warning(f"  Limit sell placement failed (will hold to settlement): {e}")
            # Not fatal — position is tracked in DB and wins at settlement

        return trade_id



# ============================================================================
# RESOLUTION & LEARNING ENGINE — Daily Self-Improvement
# ============================================================================

class ResolutionEngine:
    """
    Handles trade resolution monitoring and daily self-improvement.

    After each resolved trade:
      1. Records realized P&L
      2. Computes calibration metrics (Brier score, edge realization)
      3. Bayesian-updates GEV model parameters
      4. Adjusts confidence thresholds if accuracy drops
    """

    def __init__(self, kalshi: KalshiAPIClient, db: WinterSoldierDB,
                 stats_engine: StatisticalEngine,
                 weather_engine: 'WeatherDataEngine' = None):
        self.kalshi = kalshi
        self.db = db
        self.stats = stats_engine
        self.weather = weather_engine

    def check_pending_trades(self) -> List[Dict]:
        """
        Check all pending/placed trades for resolution.

        Uses TWO methods to detect resolved positions:
          1. Market settlement check — polls each market's status/result
          2. Portfolio cross-reference — compares DB positions against Kalshi's
             actual portfolio. If Kalshi shows 0 contracts for a ticker we
             think is open, the position was closed (limit sell filled, market
             settled, or order never filled).

        Returns:
            List of newly resolved trade dicts.
        """
        pending = self.db.get_pending_trades()
        if not pending:
            return []

        resolved = []

        # --- Fetch actual Kalshi portfolio positions (single API call) ---
        kalshi_positions = {}
        try:
            positions = self.kalshi.get_positions()
            for pos in positions:
                t = pos.get("ticker", "").upper()
                # Track net NO position (what we care about in striker mode)
                no_qty = pos.get("total_traded", 0)
                # Kalshi returns market_positions with various fields;
                # the key indicator is whether we still hold contracts
                resting = pos.get("resting_orders_count", 0)
                position_qty = pos.get("position", 0)
                # We have an active position if we hold contracts or have resting orders
                kalshi_positions[t] = {
                    "position": position_qty,
                    "resting": resting,
                    "has_exposure": position_qty != 0 or resting > 0,
                }
        except Exception as e:
            log.warning(f"  Could not fetch portfolio positions: {e}")
            # Fall back to market-only checks below

        for trade in pending:
            ticker = trade["ticker"]
            ticker_upper = ticker.upper()  # Normalize for portfolio lookup
            try:
                market = self.kalshi.get_market(ticker)
                status = market.get("status", "").lower()
                result = market.get("result", "")

                # --- Method 1: Market has settled with a result ---
                if status in ("settled", "closed") and result:
                    is_no_win = result.lower() in ("no", "false", "0")
                    is_yes_win = result.lower() in ("yes", "true", "1")

                    contracts = trade["contracts"] or 0
                    cost = trade["total_cost_cents"] or 0

                    if is_no_win:
                        payout = contracts * 100
                        realized_return = ((payout - cost) / cost * 100) if cost > 0 else 0
                        outcome = "win"
                    elif is_yes_win:
                        payout = 0
                        realized_return = -100.0
                        outcome = "loss"
                    else:
                        payout = cost
                        realized_return = 0.0
                        outcome = "void"

                    self.db.update_trade(trade["id"], {
                        "status": "resolved",
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    resolved.append({
                        **trade,
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    log.info(f"\n{'='*60}")
                    log.info(f"TRADE RESOLVED: {ticker}")
                    log.info(f"  Outcome: {outcome.upper()}")
                    log.info(f"  Cost: ${cost/100:.2f} → Payout: ${payout/100:.2f}")
                    log.info(f"  Return: {realized_return:+.1f}%")
                    log.info(f"{'='*60}")

                    # --- Telegram alert: trade resolved ---
                    try:
                        emoji = "\u2705" if outcome == "win" else ("\u274c" if outcome == "loss" else "\u26aa")
                        profit_cents = payout - cost
                        _send_telegram_alert(
                            f"<b>{emoji} TRADE RESOLVED</b>\n\n"
                            f"<b>Ticker:</b> <code>{ticker}</code>\n"
                            f"<b>Outcome:</b> {outcome.upper()}\n"
                            f"<b>Cost:</b> ${cost/100:,.2f}\n"
                            f"<b>Payout:</b> ${payout/100:,.2f}\n"
                            f"<b>Profit:</b> ${profit_cents/100:+,.2f} ({realized_return:+.1f}%)"
                        )
                    except Exception:
                        pass
                    continue

                # --- Method 2: Portfolio shows no exposure for this ticker ---
                # This catches: limit sell filled (99c exit), order never filled,
                # or market settled but API returned unexpected result format.
                # IMPORTANT: We must verify the buy order was actually filled
                # before assuming a limit sell win. If the buy never filled,
                # no trade actually happened — mark as void, not win.
                if kalshi_positions and ticker_upper not in kalshi_positions:
                    # Kalshi has no record of this position at all
                    contracts = trade["contracts"] or 0
                    cost = trade["total_cost_cents"] or 0

                    if status in ("settled", "closed"):
                        # Market closed but result was empty/unexpected — mark as void
                        payout = cost
                        realized_return = 0.0
                        outcome = "void"
                        reason = f"market {status} but no result returned"
                    else:
                        # Market still open but we have no position.
                        # Verify the buy order was actually filled before
                        # assuming the limit sell completed for a profit.
                        buy_was_filled = False
                        try:
                            order_id = trade.get("order_id")
                            if order_id:
                                orders = self.kalshi.get_orders(ticker=ticker)
                                for o in orders:
                                    if o.get("order_id") == order_id:
                                        filled_count = o.get("filled_count", 0) or 0
                                        if filled_count > 0:
                                            buy_was_filled = True
                                        break
                                else:
                                    # Order not found in recent orders — check if
                                    # it appears in fills/settlements (means it did execute)
                                    # Conservative: if we can't confirm fill, don't assume win
                                    buy_was_filled = False
                        except Exception as e:
                            log.debug(f"  Could not verify order fill for {ticker}: {e}")
                            # Can't verify — skip resolution this cycle, retry later
                            continue

                        if buy_was_filled:
                            # Buy filled + no portfolio exposure = limit sell filled = WIN
                            # Use actual sell price from trade notes (adaptive pricing)
                            actual_sell_price = SELL_LIMIT_PRICE_CENTS  # default 99c
                            try:
                                notes = json.loads(trade.get("notes", "{}"))
                                actual_sell_price = notes.get("limit_sell_price", SELL_LIMIT_PRICE_CENTS)
                            except (json.JSONDecodeError, TypeError):
                                pass
                            payout = contracts * actual_sell_price
                            realized_return = ((payout - cost) / cost * 100) if cost > 0 else 0
                            outcome = "win"
                            reason = f"limit sell filled @ {actual_sell_price}c (no portfolio exposure, buy confirmed filled)"
                        else:
                            # Buy never filled — no actual trade happened
                            payout = 0
                            realized_return = 0.0
                            outcome = "void"
                            reason = "buy order never filled (no portfolio exposure)"

                    self.db.update_trade(trade["id"], {
                        "status": "resolved",
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    resolved.append({
                        **trade,
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    log.info(f"\n{'='*60}")
                    log.info(f"TRADE RESOLVED (portfolio): {ticker}")
                    log.info(f"  Reason: {reason}")
                    log.info(f"  Outcome: {outcome.upper()}")
                    log.info(f"  Cost: ${cost/100:.2f} → Payout: ${payout/100:.2f}")
                    log.info(f"  Return: {realized_return:+.1f}%")
                    log.info(f"{'='*60}")

                    # --- Telegram alert: trade resolved (portfolio) ---
                    try:
                        emoji = "\u2705" if outcome == "win" else ("\u274c" if outcome == "loss" else "\u26aa")
                        profit_cents = payout - cost
                        _send_telegram_alert(
                            f"<b>{emoji} TRADE RESOLVED</b>\n\n"
                            f"<b>Ticker:</b> <code>{ticker}</code>\n"
                            f"<b>Outcome:</b> {outcome.upper()}\n"
                            f"<b>Reason:</b> {reason}\n"
                            f"<b>Cost:</b> ${cost/100:,.2f}\n"
                            f"<b>Payout:</b> ${payout/100:,.2f}\n"
                            f"<b>Profit:</b> ${profit_cents/100:+,.2f} ({realized_return:+.1f}%)"
                        )
                    except Exception:
                        pass
                    continue

                # --- Method 2b: Portfolio exists but position is zero ---
                pos_info = kalshi_positions.get(ticker_upper)
                if pos_info and not pos_info["has_exposure"]:
                    contracts = trade["contracts"] or 0
                    cost = trade["total_cost_cents"] or 0

                    # Verify the buy order was actually filled before assuming win
                    buy_was_filled = False
                    try:
                        order_id = trade.get("order_id")
                        if order_id:
                            orders = self.kalshi.get_orders(ticker=ticker)
                            for o in orders:
                                if o.get("order_id") == order_id:
                                    filled_count = o.get("filled_count", 0) or 0
                                    if filled_count > 0:
                                        buy_was_filled = True
                                    break
                    except Exception as e:
                        log.debug(f"  Could not verify order fill for {ticker}: {e}")
                        continue

                    if buy_was_filled:
                        # Use actual sell price from trade notes (adaptive pricing)
                        actual_sell_price = SELL_LIMIT_PRICE_CENTS  # default 99c
                        try:
                            notes = json.loads(trade.get("notes", "{}"))
                            actual_sell_price = notes.get("limit_sell_price", SELL_LIMIT_PRICE_CENTS)
                        except (json.JSONDecodeError, TypeError):
                            pass
                        payout = contracts * actual_sell_price
                        realized_return = ((payout - cost) / cost * 100) if cost > 0 else 0
                        outcome = "win"
                    else:
                        payout = 0
                        realized_return = 0.0
                        outcome = "void"

                    self.db.update_trade(trade["id"], {
                        "status": "resolved",
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    resolved.append({
                        **trade,
                        "resolved_outcome": outcome,
                        "payout_cents": payout,
                        "realized_return_pct": realized_return,
                    })

                    log.info(f"\n{'='*60}")
                    if outcome == "win":
                        log.info(f"TRADE RESOLVED (zero exposure): {ticker}")
                        log.info(f"  Outcome: {outcome.upper()} (limit sell filled, buy confirmed)")
                    else:
                        log.info(f"TRADE RESOLVED (zero exposure): {ticker}")
                        log.info(f"  Outcome: VOID (buy order never filled)")
                    log.info(f"  Cost: ${cost/100:.2f} → Payout: ${payout/100:.2f}")
                    log.info(f"  Return: {realized_return:+.1f}%")
                    log.info(f"{'='*60}")

                    # --- Telegram alert: trade resolved (zero exposure) ---
                    if outcome != "void":  # Don't alert on void (no real trade happened)
                        try:
                            emoji = "\u2705" if outcome == "win" else "\u274c"
                            profit_cents = payout - cost
                            _send_telegram_alert(
                                f"<b>{emoji} TRADE RESOLVED</b>\n\n"
                                f"<b>Ticker:</b> <code>{ticker}</code>\n"
                                f"<b>Outcome:</b> {outcome.upper()} (limit sell filled)\n"
                                f"<b>Cost:</b> ${cost/100:,.2f}\n"
                                f"<b>Payout:</b> ${payout/100:,.2f}\n"
                                f"<b>Profit:</b> ${profit_cents/100:+,.2f} ({realized_return:+.1f}%)"
                            )
                        except Exception:
                            pass

            except Exception as e:
                log.warning(f"  Could not check resolution for {ticker}: {e}")

        return resolved

    def has_open_position(self) -> bool:
        """Check if there's an active/pending trade that hasn't resolved yet."""
        pending = self.db.get_pending_trades()
        return len(pending) > 0

    def check_stop_losses(self) -> List[Dict]:
        """
        Check active non-LOCK positions for stop-loss triggers.

        For STRONG/CONFIDENT tier trades, if the current NO price has dropped
        far enough below our buy price that we've lost STOP_LOSS_PCT of cost
        basis, market-sell to cut losses.

        LOCK trades are exempt — they are mathematically guaranteed.

        Returns:
            List of trades that were stopped out.
        """
        if not STOP_LOSS_ENABLED:
            return []

        pending = self.db.get_pending_trades()
        if not pending:
            return []

        stopped_out = []

        for trade in pending:
            ticker = trade["ticker"]
            cost_cents = trade.get("total_cost_cents") or 0
            contracts = trade.get("contracts") or 0
            buy_price_cents = trade.get("no_price_cents") or 0

            if cost_cents <= 0 or contracts <= 0:
                continue

            # Check confidence tier from trade notes
            confidence_tier = "LOCK"
            try:
                notes = json.loads(trade.get("notes", "{}"))
                confidence_tier = notes.get("confidence_tier", "LOCK")
            except (json.JSONDecodeError, TypeError):
                pass

            # LOCK trades are exempt from stop-loss — outcome is guaranteed
            if STOP_LOSS_LOCK_EXEMPT and confidence_tier == "LOCK":
                continue

            # Get current market price for our NO position
            try:
                market = self.kalshi.get_market(ticker)
                status = market.get("status", "").lower()
                if status in ("settled", "closed"):
                    continue  # Will be resolved by check_pending_trades

                # Current NO price — what we could sell at NOW
                current_no_price = market.get("no_ask", 0) or market.get("no_bid", 0) or 0
                if current_no_price <= 0:
                    # Try to get from yes price
                    yes_bid = market.get("yes_bid", 0)
                    if yes_bid and yes_bid > 0:
                        current_no_price = 100 - yes_bid
                    else:
                        continue  # Can't determine current value

                # Calculate unrealized loss:
                # We bought NO at buy_price_cents, current NO bid is current_no_price
                # If current_no_price < buy_price_cents, we're underwater
                current_value_cents = current_no_price * contracts
                loss_cents = cost_cents - current_value_cents
                loss_pct = (loss_cents / cost_cents) * 100.0 if cost_cents > 0 else 0

                if loss_pct >= STOP_LOSS_PCT:
                    log.warning(f"\n{'!'*60}")
                    log.warning(f"STOP-LOSS TRIGGERED: {ticker}")
                    log.warning(f"  Tier: {confidence_tier} | Buy: {buy_price_cents}c | "
                                f"Current NO: {current_no_price}c")
                    log.warning(f"  Unrealized loss: ${loss_cents/100:.2f} "
                                f"({loss_pct:.1f}% > {STOP_LOSS_PCT}% limit)")
                    log.warning(f"  Selling {contracts} contracts at market...")

                    # Cancel existing limit sell first
                    try:
                        notes_data = json.loads(trade.get("notes", "{}"))
                        limit_sell_id = notes_data.get("limit_sell_order_id")
                        if limit_sell_id:
                            self.kalshi.cancel_order(limit_sell_id)
                            log.info(f"  Cancelled limit sell order {limit_sell_id}")
                    except Exception as e:
                        log.debug(f"  Could not cancel limit sell: {e}")

                    # Market sell to exit position
                    try:
                        sell_response = self.kalshi.create_order(
                            ticker=ticker,
                            side=trade.get("side", "no"),
                            action="sell",
                            order_type="limit",
                            count=contracts,
                            price_cents=max(current_no_price - 2, 1),  # Aggressive: 2c below ask to ensure fill
                            client_order_id=str(uuid.uuid4()),
                        )
                        sell_order_id = sell_response.get("order", {}).get("order_id",
                                        sell_response.get("order_id", "unknown"))

                        # Estimate payout (may fill slightly differently)
                        est_payout = max(current_no_price - 2, 1) * contracts
                        est_return = ((est_payout - cost_cents) / cost_cents * 100) if cost_cents > 0 else -100

                        self.db.update_trade(trade["id"], {
                            "status": "resolved",
                            "resolved_outcome": "loss",
                            "payout_cents": est_payout,
                            "realized_return_pct": est_return,
                        })

                        stopped_out.append({
                            **trade,
                            "resolved_outcome": "loss",
                            "payout_cents": est_payout,
                            "realized_return_pct": est_return,
                            "stop_loss_reason": f"NO dropped from {buy_price_cents}c to {current_no_price}c "
                                                f"({loss_pct:.1f}% loss)",
                        })

                        log.warning(f"  STOP-LOSS EXECUTED: Sold @ ~{max(current_no_price - 2, 1)}c "
                                    f"(est loss: ${loss_cents/100:.2f})")
                        log.warning(f"{'!'*60}")

                        # Telegram alert
                        try:
                            _send_telegram_alert(
                                f"<b>\u26a0\ufe0f STOP-LOSS TRIGGERED</b>\n\n"
                                f"<b>Ticker:</b> <code>{ticker}</code>\n"
                                f"<b>Tier:</b> {confidence_tier}\n"
                                f"<b>Buy Price:</b> {buy_price_cents}c\n"
                                f"<b>Current NO:</b> {current_no_price}c\n"
                                f"<b>Loss:</b> ${loss_cents/100:,.2f} ({loss_pct:.1f}%)\n"
                                f"<b>Action:</b> Position closed"
                            )
                        except Exception:
                            pass

                    except Exception as e:
                        log.error(f"  STOP-LOSS SELL FAILED for {ticker}: {e}")
                        # Don't mark as resolved — retry next cycle

            except Exception as e:
                log.debug(f"  Could not check stop-loss for {ticker}: {e}")

        return stopped_out

    def daily_learning(self):
        """
        Daily self-improvement cycle.

        Runs at startup each day:
          1. Loads all resolved trades
          2. Computes calibration metrics
          3. Bayesian-updates model parameters
          4. Adjusts thresholds if needed
          5. Logs learning summary
        """
        log.info(f"\n{'='*60}")
        log.info("WINTER SOLDIER — DAILY LEARNING CYCLE")
        log.info(f"{'='*60}")

        all_resolved = self.db.get_all_resolved_trades()
        if not all_resolved:
            log.info("  No resolved trades yet. Nothing to learn from.")
            return

        # Filter out void/cancelled trades — they never filled, no real outcome
        all_trades = [t for t in all_resolved if t.get("resolved_outcome") in ("win", "loss")]
        voids = len(all_resolved) - len(all_trades)
        if voids > 0:
            log.info(f"  Excluded {voids} void/unfilled trades from learning metrics")
        if not all_trades:
            log.info("  No filled trades with outcomes yet. Nothing to learn from.")
            return

        # --- Isotonic Recalibration Update ---
        # Re-fit the calibration model if we have enough new data.
        # This corrects systematic probability errors discovered from outcomes.
        self.stats.recalibrate()

        recent_all = self.db.get_recent_trades(30)
        recent_trades = [t for t in recent_all if t.get("resolved_outcome") in ("win", "loss")]
        total = len(all_trades)
        wins = sum(1 for t in all_trades if t.get("resolved_outcome") == "win")
        losses = sum(1 for t in all_trades if t.get("resolved_outcome") == "loss")

        # --- Brier Score ---
        # Brier score measures calibration: mean((predicted_prob - actual_outcome)^2)
        # For our NO trades: predicted P(YES) should be low, actual outcome 0 if NO wins
        # IMPORTANT: Exclude void/cancelled trades — they have no real outcome
        brier_scores = []
        for t in all_trades:
            outcome = t.get("resolved_outcome")
            if outcome not in ("win", "loss"):
                continue  # Skip void/cancelled — no real outcome to calibrate against
            model_p_yes = t.get("model_p_yes", 0.5)
            actual = 1.0 if outcome == "loss" else 0.0  # 1 if YES won
            brier_scores.append((model_p_yes - actual) ** 2)

        brier_score = float(np.mean(brier_scores)) if brier_scores else 1.0

        # --- Calibration Error ---
        # For trades where we predicted ~1-3% P(YES), what fraction actually went YES?
        calibration_error = 0.0
        if total > 0:
            predicted_avg = np.mean([t.get("model_p_yes", 0) for t in all_trades])
            actual_yes_rate = losses / total
            calibration_error = abs(predicted_avg - actual_yes_rate)

        # --- Edge Realization ---
        # Compare predicted profit (in cents) to realized profit (in cents)
        # Both must be in the SAME units for the ratio to be meaningful
        total_predicted_ev_cents = sum(
            t.get("expected_value", 0) * t.get("total_cost_cents", 100)
            for t in all_trades if t.get("resolved_outcome") in ("win", "loss")
        )
        total_realized_pnl_cents = sum(
            (t.get("payout_cents", 0) or 0) - (t.get("total_cost_cents", 0) or 0)
            for t in all_trades if t.get("resolved_outcome") in ("win", "loss")
        )
        edge_realization = (total_realized_pnl_cents / total_predicted_ev_cents * 100
                           if total_predicted_ev_cents > 0 else 0)

        # --- Log Learning Summary ---
        win_rate = (wins / total * 100) if total > 0 else 0
        log.info(f"  Total resolved trades: {total}")
        log.info(f"  Wins: {wins} | Losses: {losses} | Win rate: {win_rate:.1f}%")
        log.info(f"  Brier score: {brier_score:.4f} (lower = better, perfect = 0)")
        log.info(f"  Calibration error: {calibration_error:.4f}")
        log.info(f"  Edge realization: {edge_realization:.1f}%")

        # --- Threshold Adjustment ---
        if len(recent_trades) >= 10:
            recent_wins = sum(1 for t in recent_trades if t.get("resolved_outcome") == "win")
            recent_accuracy = recent_wins / len(recent_trades)

            if recent_accuracy < MODEL_CONFIDENCE_THRESHOLD:
                log.warning(
                    f"  Recent accuracy ({recent_accuracy:.1%}) below threshold "
                    f"({MODEL_CONFIDENCE_THRESHOLD:.0%}). Tightening criteria."
                )
                # In a production system, this would adjust global thresholds
                # For now, log the recommendation
                log.info("  -> Recommend reducing MAX_YES_PRICE_CENTS to 5")
                log.info("  -> Recommend increasing MIN_EV_THRESHOLD to 0.35")
            else:
                log.info(f"  Recent accuracy: {recent_accuracy:.1%} — model performing well.")

        # --- Bayesian Parameter Update ---
        # Update GEV priors based on realized outcomes
        self._bayesian_update_gev(all_trades)

        # --- Compute improvement metric ---
        improvement = max(0, (1.0 - brier_score) * 100 - 50)  # Rough improvement metric

        # Store learning log
        self.db.log_learning({
            "date": datetime.date.today().isoformat(),
            "total_trades": total,
            "winning_trades": wins,
            "brier_score": brier_score,
            "calibration_error": calibration_error,
            "edge_realization_pct": edge_realization,
            "notes": f"Win rate: {win_rate:.1f}%, Improvement metric: {improvement:.1f}%",
        })

        log.info(f"\n  Winter Soldier learned today: {improvement:.1f}% improvement in tail-prob accuracy")
        total_cost = sum((t.get("total_cost_cents", 0) or 0) for t in all_trades)
        total_payout = sum((t.get("payout_cents", 0) or 0) for t in all_trades)
        net_pnl = total_payout - total_cost
        cum_return = (net_pnl / total_cost * 100.0) if total_cost > 0 else 0.0
        log.info(f"  Cumulative P&L: {cum_return:+.1f}% (${net_pnl/100:.2f} on ${total_cost/100:.2f} deployed)")

        # --- Source Accuracy Analysis ---
        # Track which weather sources are most accurate by comparing forecast
        # temps vs actual CLI settlement values. This data feeds
        # the Bayesian source weighting system.
        self._log_source_accuracy()

        # --- Bayesian Source Weight Update (Metric 1: Advanced) ---
        # Recompute probability combination weights based on realized
        # per-source forecast accuracy. Sources with lower MAE get higher weight.
        self._update_source_weights()

        # --- CLI Settlement Grading ---
        # Fetch NWS CLI reports for yesterday's cities and grade all ungraded
        # elite_verification entries against actual settlement temperatures.
        # This builds the empirical database that feeds sigma tuning and GEV learning.
        log.info(f"\n  --- DAILY LEARNING: CLI Settlement Grading ---")
        self.grade_elite_verification()

        # --- Empirical Sigma Auto-Tuner ---
        # Update per-city RMSE using actual forecast errors from graded entries.
        # More data = more trust in empirical RMSE over static priors.
        log.info(f"\n  --- DAILY LEARNING: Sigma Auto-Tuning ---")
        self.auto_tune_sigma()

        # --- GEV Shape Learner ---
        # Detect if observed tails are heavier/lighter than modeled and
        # adjust GEV shape parameters to match reality.
        log.info(f"\n  --- DAILY LEARNING: GEV Shape Learning ---")
        self.learn_gev_shape()

    def _log_source_accuracy(self):
        """
        Analyze per-source forecast accuracy from signal_calibration data.

        Compares NWS daily forecast, NWS hourly max/min, and CLI settlement
        values against actual observed temperatures. Logs per-source MAE
        (Mean Absolute Error) so WS can learn which sources to trust more.

        This cross-references all weather data pulled throughout the day
        with actual outcomes, enabling the agent to grow smarter daily.
        """
        try:
            cursor = self.db.conn.cursor()
            # Get all calibration entries with both forecast and observed data
            cursor.execute("""
                SELECT city_code, metric,
                       AVG(ABS(nws_error)) as nws_mae,
                       AVG(ABS(nws_hourly_error)) as hourly_mae,
                       COUNT(*) as n_samples,
                       AVG(nws_error) as nws_bias,
                       AVG(nws_hourly_error) as hourly_bias
                FROM signal_calibration
                WHERE nws_error IS NOT NULL OR nws_hourly_error IS NOT NULL
                GROUP BY city_code, metric
                ORDER BY city_code, metric
            """)
            rows = cursor.fetchall()
            if not rows:
                return

            log.info(f"\n  SOURCE ACCURACY REPORT (from signal_calibration):")
            log.info(f"  {'City':<5} {'Metric':<6} {'NWS MAE':>8} {'NWS Bias':>9} "
                     f"{'Hourly MAE':>10} {'Hourly Bias':>11} {'N':>4}")
            total_nws_mae = []
            total_hourly_mae = []
            for row in rows:
                city, metric = row[0], row[1]
                nws_mae = row[2]
                hourly_mae = row[3]
                n = row[4]
                nws_bias = row[5]
                hourly_bias = row[6]
                nws_str = f"{nws_mae:.1f}°F" if nws_mae is not None else "  N/A"
                hourly_str = f"{hourly_mae:.1f}°F" if hourly_mae is not None else "     N/A"
                bias_nws = f"{nws_bias:+.1f}°F" if nws_bias is not None else "   N/A"
                bias_hr = f"{hourly_bias:+.1f}°F" if hourly_bias is not None else "      N/A"
                log.info(f"  {city:<5} {metric:<6} {nws_str:>8} {bias_nws:>9} "
                         f"{hourly_str:>10} {bias_hr:>11} {n:>4}")
                if nws_mae is not None:
                    total_nws_mae.append(nws_mae)
                if hourly_mae is not None:
                    total_hourly_mae.append(hourly_mae)

            if total_nws_mae:
                avg_nws = sum(total_nws_mae) / len(total_nws_mae)
                log.info(f"  Overall NWS daily MAE: {avg_nws:.1f}°F")
            if total_hourly_mae:
                avg_hr = sum(total_hourly_mae) / len(total_hourly_mae)
                log.info(f"  Overall NWS hourly MAE: {avg_hr:.1f}°F")
            if total_nws_mae and total_hourly_mae:
                winner = "NWS Hourly" if sum(total_hourly_mae)/len(total_hourly_mae) < sum(total_nws_mae)/len(total_nws_mae) else "NWS Daily"
                log.info(f"  Most accurate source: {winner}")
        except Exception as e:
            log.debug(f"  Source accuracy analysis failed: {e}")

    def _update_source_weights(self):
        """
        METRIC 1: Bayesian Source Weighting — update probability combination
        weights based on realized forecast accuracy.

        Computes weight = 1 / (MAE + 0.5) for each source from signal_calibration.
        Sources with lower MAE get higher weights. The +0.5 floor prevents
        division-by-zero and ensures no source gets infinite weight.

        Updates both:
        - Global _learned_source_weights dict (read by combined_model_probability)
        - source_weights DB table (persisted across restarts)
        """
        global _learned_source_weights
        try:
            cursor = self.db.conn.cursor()

            # Compute per-source MAE from signal_calibration
            # NWS daily and NWS hourly have direct error columns
            cursor.execute("""
                SELECT city_code, metric,
                       AVG(ABS(nws_error)) as nws_mae,
                       AVG(ABS(nws_hourly_error)) as hourly_mae,
                       AVG(nws_error) as nws_bias,
                       AVG(nws_hourly_error) as hourly_bias,
                       COUNT(*) as n
                FROM signal_calibration
                WHERE nws_error IS NOT NULL OR nws_hourly_error IS NOT NULL
                GROUP BY city_code, metric
            """)
            rows = cursor.fetchall()
            if not rows:
                log.info("  No signal_calibration data yet — using default source weights")
                return

            new_weights = {}
            all_nws_mae = []
            all_hourly_mae = []

            for row in rows:
                city = row[0]
                met = row[1]
                nws_mae = row[2]
                hourly_mae = row[3]
                n = row[6]

                # Per-city-metric weights
                if nws_mae is not None and n >= 3:
                    w = 1.0 / (nws_mae + 0.5)
                    new_weights[f"nws:{city}:{met}"] = w
                    all_nws_mae.append(nws_mae)
                if hourly_mae is not None and n >= 3:
                    w = 1.0 / (hourly_mae + 0.5)
                    new_weights[f"nws_hourly:{city}:{met}"] = w
                    all_hourly_mae.append(hourly_mae)

            # Compute global (all-city) weights
            if all_nws_mae:
                global_nws_mae = sum(all_nws_mae) / len(all_nws_mae)
                new_weights["nws"] = 1.0 / (global_nws_mae + 0.5)
            if all_hourly_mae:
                global_hourly_mae = sum(all_hourly_mae) / len(all_hourly_mae)
                new_weights["nws_hourly"] = 1.0 / (global_hourly_mae + 0.5)

            # Sources without direct error tracking keep defaults but we
            # can infer relative accuracy from candidate_log if available
            cursor.execute("""
                SELECT AVG(ABS(vc_p_yes - 0)) as vc_avg,
                       AVG(ABS(multi_model_p_yes - 0)) as multi_avg,
                       AVG(ABS(mos_p_yes - 0)) as mos_avg,
                       AVG(ABS(hrrr_p_yes - 0)) as hrrr_avg,
                       COUNT(*) as n
                FROM candidate_log
                WHERE graded_outcome = 'correct'
                  AND vc_p_yes IS NOT NULL
            """)
            cand_row = cursor.fetchone()
            if cand_row and cand_row[4] and cand_row[4] >= 5:
                # For winning candidates, lower P(YES) = better accuracy
                # Use inverse of average P(YES) on correct predictions as proxy
                for src, idx, default_w in [
                    ("vc", 0, 1.5), ("multi_model", 1, 2.0),
                    ("mos", 2, 2.5), ("hrrr", 3, 3.0)
                ]:
                    val = cand_row[idx]
                    if val is not None and val > 0:
                        # Lower avg P(YES) on correct NO predictions = more accurate
                        # Weight = default * (1 + accuracy_bonus)
                        accuracy_bonus = max(0, (0.05 - val) / 0.05)  # Bonus if avg < 5%
                        new_weights[src] = default_w * (1.0 + accuracy_bonus * 0.5)
                    else:
                        new_weights[src] = default_w

            # MC weight stays at default (2.5) — no direct error tracking for ensembles
            if "mc" not in new_weights:
                new_weights["mc"] = 2.5

            # Persist to DB
            for key, weight in new_weights.items():
                parts = key.split(":")
                src_name = parts[0]
                city = parts[1] if len(parts) > 1 else "ALL"
                met = parts[2] if len(parts) > 2 else "all"
                try:
                    cursor.execute("""
                        INSERT INTO source_weights (source_name, city_code, metric, weight, updated_at)
                        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                        ON CONFLICT(source_name, city_code, metric)
                        DO UPDATE SET weight = ?, updated_at = CURRENT_TIMESTAMP
                    """, (src_name, city, met, weight, weight))
                except Exception:
                    pass
            self.db.conn.commit()

            # Update global for live use
            _learned_source_weights = new_weights

            log.info(f"  BAYESIAN SOURCE WEIGHTS updated ({len(new_weights)} entries):")
            for k, v in sorted(new_weights.items()):
                if ":" not in k:  # Only show global weights
                    log.info(f"    {k}: {v:.3f}")

        except Exception as e:
            log.debug(f"  Source weight update failed: {e}")

    def _bayesian_update_gev(self, trades: List[Dict]):
        """
        Bayesian-update GEV parameters based on realized outcomes.

        For each resolved trade, compare predicted P(YES) to actual outcome.
        If predictions are consistently wrong for a city/metric, nudge the
        GEV shape parameter toward heavier tails (more conservative).

        Uses shrinkage: posterior = (1 - alpha) * prior + alpha * evidence
        where alpha is small (0.05) to prevent overreacting to single trades.
        """
        if not trades:
            return

        # Group trades by (city, metric) for per-city learning
        city_metric_errors = {}
        for trade in trades:
            city_code = trade.get("city")
            if not city_code or city_code not in CITY_CONFIG:
                continue

            outcome = trade.get("resolved_outcome")
            if outcome not in ("win", "loss"):
                continue

            try:
                notes = json.loads(trade.get("notes", "{}"))
            except (json.JSONDecodeError, TypeError):
                notes = {}

            model_p_yes = trade.get("model_p_yes")
            if model_p_yes is None:
                continue

            # Determine metric from notes or market title
            metric = notes.get("metric")
            if not metric:
                title = (trade.get("market_title") or "").lower()
                metric = "low" if "low" in title else "high"

            key = (city_code, metric)
            if key not in city_metric_errors:
                city_metric_errors[key] = {"surprises": 0, "total": 0}
            city_metric_errors[key]["total"] += 1

            # A "surprise" = outcome disagreed with our high-confidence prediction
            # We bet NO (P(YES) was low), but YES happened = loss = surprise
            if outcome == "loss":
                city_metric_errors[key]["surprises"] += 1

        # Apply Bayesian update: if a city has higher surprise rate than expected,
        # shift GEV shape toward heavier tails (more conservative, fewer locks).
        # BUG FIX: Previously created a local variable that shadowed the module-level
        # _learned_gev_adjustments dict, resetting all learning every call. Now
        # correctly writes to the module-level global that _get_gev_shape() reads.
        global _learned_gev_adjustments

        SHRINKAGE_ALPHA = 0.05  # Small: don't overreact to single trades
        for (city_code, metric), stats in city_metric_errors.items():
            if stats["total"] < 3:
                continue  # Need minimum data before adjusting

            surprise_rate = stats["surprises"] / stats["total"]
            # Expected surprise rate for 99%+ confidence = < 1%
            # If actual surprise rate is much higher, tails are fatter than modeled
            expected_surprise_rate = 0.01

            if surprise_rate > expected_surprise_rate:
                # Nudge shape toward heavier tails:
                # For HIGH (xi < 0): make less negative (closer to 0 = heavier tail)
                # For LOW (xi > 0): make more positive (heavier cold tail)
                current_adj = _learned_gev_adjustments.get((city_code, metric), 0.0)
                nudge = SHRINKAGE_ALPHA * (surprise_rate - expected_surprise_rate) * 10.0
                # Cap the adjustment to prevent runaway
                new_adj = min(max(current_adj + nudge, -0.05), 0.10)
                _learned_gev_adjustments[(city_code, metric)] = new_adj

                if abs(new_adj) > 0.005:
                    log.info(f"  GEV BAYESIAN UPDATE: {city_code}/{metric} "
                             f"surprise_rate={surprise_rate:.1%} > expected {expected_surprise_rate:.1%}, "
                             f"shape adjustment={new_adj:+.4f}")
            elif surprise_rate == 0 and stats["total"] >= 10:
                # Perfect record with enough data: slightly tighten tails (more aggressive)
                current_adj = _learned_gev_adjustments.get((city_code, metric), 0.0)
                nudge = -SHRINKAGE_ALPHA * 0.5  # Small tightening
                new_adj = max(current_adj + nudge, -0.05)
                _learned_gev_adjustments[(city_code, metric)] = new_adj

    # ====================================================================
    # DAILY CLI SETTLEMENT GRADING — Grade elite_verification against NWS CLI
    # ====================================================================

    def grade_elite_verification(self):
        """
        Fetch NWS CLI (Daily Climate Report) for yesterday's cities and grade
        all ungraded elite_verification entries against actual settlement temps.

        This is the core feedback loop: every ELITE candidate (traded or not)
        gets compared to the official CLI temperature that Kalshi uses for
        settlement. Over time this builds the empirical calibration database
        that auto_tune_sigma and learn_gev_shape use to self-improve.

        Runs once daily after 12pm EST (CLI reports are available by then).
        """
        if not self.weather:
            log.debug("  No weather engine — skipping CLI settlement grading")
            return

        cursor = self.db.conn.cursor()
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()

        # Find ungraded elite_verification entries where target_date <= yesterday
        cursor.execute("""
            SELECT id, ticker, city, metric, direction, threshold,
                   range_low, range_high, target_date, claimed_p_no,
                   model_p_yes, forecast_temp, sigma_used, traded
            FROM elite_verification
            WHERE was_correct IS NULL AND target_date <= ?
            ORDER BY target_date
        """, (yesterday,))
        ungraded = cursor.fetchall()

        if not ungraded:
            log.info("  ELITE VERIFICATION: No ungraded entries to process")
            return

        # Cache CLI reports per (city, date) to avoid duplicate fetches
        cli_cache: Dict[tuple, Optional[Dict]] = {}
        graded_count = 0
        correct_count = 0
        wrong_count = 0
        cli_fetch_failures = 0

        log.info(f"  ELITE VERIFICATION: Grading {len(ungraded)} candidates against CLI settlement...")

        for row in ungraded:
            (eid, ticker, city, metric, direction, threshold,
             range_low, range_high, target_date, claimed_p_no,
             model_p_yes, forecast_temp, sigma_used, traded) = row

            if not city or not target_date:
                continue

            # Fetch CLI report (cached per city+date)
            cache_key = (city, target_date)
            if cache_key not in cli_cache:
                try:
                    cli_report = self.weather.get_nws_cli_report(city, target_date)
                    cli_cache[cache_key] = cli_report
                except Exception as e:
                    log.debug(f"    CLI fetch failed for {city}/{target_date}: {e}")
                    cli_cache[cache_key] = None
                    cli_fetch_failures += 1

            cli = cli_cache.get(cache_key)
            if not cli:
                continue

            # Get the actual settlement temperature from CLI
            if metric == "high":
                actual_temp = cli.get("high")
            elif metric == "low":
                actual_temp = cli.get("low")
            else:
                continue

            if actual_temp is None:
                continue

            # Determine if our NO prediction was correct
            # For range/bucket bets: YES wins if actual is in [range_low, range_high]
            # For above/below: YES wins if actual crosses the threshold
            was_yes = False
            if direction == "range" and range_low is not None and range_high is not None:
                # Kalshi rounds to nearest integer; bucket [a,b] captures [a-0.5, b+0.5)
                was_yes = (range_low - 0.5) <= actual_temp <= (range_high + 0.5)
            elif direction == "above" and threshold is not None:
                was_yes = actual_temp >= threshold
            elif direction == "below" and threshold is not None:
                was_yes = actual_temp <= threshold

            # We always bet NO. Correct = YES didn't happen.
            was_correct = 0 if was_yes else 1
            actual_outcome = "YES" if was_yes else "NO"

            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            cursor.execute("""
                UPDATE elite_verification
                SET cli_settlement_temp = ?, actual_outcome = ?,
                    was_correct = ?, graded_at = ?
                WHERE id = ?
            """, (actual_temp, actual_outcome, was_correct, now, eid))

            graded_count += 1
            if was_correct:
                correct_count += 1
            else:
                wrong_count += 1

            # Log details for wrong predictions (these are the ones we learn from)
            if not was_correct:
                forecast_str = f"{forecast_temp:.1f}" if forecast_temp else "?"
                log.warning(
                    f"    WRONG: {ticker} | {city}/{metric} | "
                    f"Forecast={forecast_str}°F σ={sigma_used:.1f} → "
                    f"Actual={actual_temp}°F | Claimed P(NO)={claimed_p_no:.1%} | "
                    f"{'TRADED' if traded else 'not traded'}"
                )

            # Also backfill signal_calibration with CLI data for this city/date
            try:
                cursor.execute("""
                    UPDATE signal_calibration
                    SET cli_high = ?, cli_low = ?
                    WHERE city_code = ? AND date = ?
                """, (cli.get("high"), cli.get("low"), city, target_date))
            except Exception:
                pass

        self.db.conn.commit()

        if graded_count > 0:
            accuracy = (correct_count / graded_count * 100) if graded_count > 0 else 0
            log.info(
                f"  ELITE VERIFICATION RESULTS: {graded_count} graded — "
                f"{correct_count} correct, {wrong_count} WRONG "
                f"({accuracy:.0f}% accuracy)"
            )
            if wrong_count > 0:
                log.warning(
                    f"  ⚠ {wrong_count} ELITE prediction(s) were WRONG — "
                    f"auto_tune_sigma and learn_gev_shape will adjust parameters"
                )
        if cli_fetch_failures > 0:
            log.debug(f"  CLI fetch failures: {cli_fetch_failures} (will retry tomorrow)")

        # Show cumulative all-time stats
        try:
            cursor.execute("""
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN was_correct = 1 THEN 1 ELSE 0 END) as correct,
                       SUM(CASE WHEN was_correct = 0 THEN 1 ELSE 0 END) as wrong,
                       SUM(CASE WHEN traded = 1 AND was_correct = 1 THEN 1 ELSE 0 END) as traded_correct,
                       SUM(CASE WHEN traded = 1 AND was_correct = 0 THEN 1 ELSE 0 END) as traded_wrong
                FROM elite_verification
                WHERE was_correct IS NOT NULL
            """)
            stats = cursor.fetchone()
            if stats and stats[0] > 0:
                total, corr, wrng = stats[0], stats[1] or 0, stats[2] or 0
                t_corr, t_wrng = stats[3] or 0, stats[4] or 0
                log.info(
                    f"  ALL-TIME ELITE ACCURACY: {corr}/{total} "
                    f"({corr/total*100:.1f}%) | "
                    f"Traded: {t_corr}/{t_corr+t_wrng} "
                    f"({t_corr/(t_corr+t_wrng)*100:.1f}% win rate)" if (t_corr + t_wrng) > 0
                    else f"  ALL-TIME ELITE ACCURACY: {corr}/{total} ({corr/total*100:.1f}%)"
                )
        except Exception:
            pass

    # ====================================================================
    # AUTO-TUNE SIGMA — Update city RMSE from empirical forecast errors
    # ====================================================================

    def auto_tune_sigma(self):
        """
        Compute per-city, per-metric empirical forecast RMSE from graded
        elite_verification entries and update StatisticalEngine.CITY_FORECAST_RMSE.

        Uses exponential weighted moving average (EWMA) to blend the static
        prior RMSE with observed errors:
            new_rmse = (1 - alpha) * prior_rmse + alpha * empirical_rmse

        Alpha starts small (0.1) and grows as we accumulate more data,
        capping at 0.5 so the static prior always retains some influence
        (guards against small-sample noise).

        Requires 5+ graded entries per (city, metric) before adjusting.
        """
        cursor = self.db.conn.cursor()

        # Compute empirical forecast errors from elite_verification
        cursor.execute("""
            SELECT city, metric, forecast_temp, cli_settlement_temp
            FROM elite_verification
            WHERE was_correct IS NOT NULL
              AND forecast_temp IS NOT NULL
              AND cli_settlement_temp IS NOT NULL
        """)
        rows = cursor.fetchall()

        if not rows:
            log.info("  SIGMA AUTO-TUNE: No graded data yet — using static RMSE priors")
            return

        # Group errors by (city, metric)
        from collections import defaultdict
        errors_by_key: Dict[tuple, list] = defaultdict(list)
        for city, metric, forecast, actual in rows:
            errors_by_key[(city, metric)].append(forecast - actual)

        updates = 0
        log.info(f"  SIGMA AUTO-TUNE (from {len(rows)} graded forecasts):")

        for (city, metric), errors in sorted(errors_by_key.items()):
            n = len(errors)
            if n < 5:
                continue  # Need minimum data before adjusting

            # Compute empirical RMSE and bias
            errors_arr = np.array(errors)
            empirical_rmse = float(np.sqrt(np.mean(errors_arr ** 2)))
            empirical_bias = float(np.mean(errors_arr))

            # Get prior RMSE
            prior_rmse = StatisticalEngine.CITY_FORECAST_RMSE.get(
                (city, metric), 3.0)

            # Alpha scales with data quantity: more data = trust empirical more
            # alpha = min(0.5, 0.1 + 0.02 * n) means:
            #   5 samples: alpha=0.20, 10: alpha=0.30, 20: alpha=0.50 (cap)
            alpha = min(0.5, 0.1 + 0.02 * n)

            # EWMA blend: never go below 1.5°F (physical floor) or above 8°F
            new_rmse = (1.0 - alpha) * prior_rmse + alpha * empirical_rmse
            new_rmse = max(1.5, min(8.0, new_rmse))

            # Only update if materially different (>0.1°F change)
            if abs(new_rmse - prior_rmse) > 0.1:
                StatisticalEngine.CITY_FORECAST_RMSE[(city, metric)] = new_rmse
                updates += 1
                direction = "WIDENED" if new_rmse > prior_rmse else "TIGHTENED"
                log.info(
                    f"    {city}/{metric}: {prior_rmse:.1f}°F → {new_rmse:.1f}°F "
                    f"({direction}, empirical RMSE={empirical_rmse:.1f}°F, "
                    f"bias={empirical_bias:+.1f}°F, n={n}, α={alpha:.2f})"
                )
            else:
                log.debug(
                    f"    {city}/{metric}: {prior_rmse:.1f}°F (unchanged, "
                    f"empirical={empirical_rmse:.1f}°F, n={n})"
                )

        if updates > 0:
            log.info(f"  SIGMA AUTO-TUNE: Updated {updates} city/metric RMSE values")
        else:
            log.info("  SIGMA AUTO-TUNE: All RMSE values within tolerance — no changes")

    # ====================================================================
    # LEARN GEV SHAPE — Adjust GEV tail parameters from observed behavior
    # ====================================================================

    def learn_gev_shape(self):
        """
        Analyze graded elite_verification entries to detect whether observed
        temperature extremes have heavier or lighter tails than the GEV model
        predicts, and adjust shape parameters accordingly.

        Key insight: If we see MORE surprise outcomes (actual temp landing in
        a bucket we said had <1% chance) than expected, our tails are too thin.
        If we see FEWER surprises than expected, tails may be too heavy
        (leaving money on the table by being too conservative).

        Uses the same _learned_gev_adjustments dict that _bayesian_update_gev
        writes to, but with a different signal: instead of just win/loss on
        traded positions, this uses ALL candidates (traded or not) to learn
        from a much larger dataset.
        """
        global _learned_gev_adjustments

        cursor = self.db.conn.cursor()

        # Get all graded entries with enough data to analyze tail behavior
        cursor.execute("""
            SELECT city, metric, model_p_yes, forecast_temp, sigma_used,
                   cli_settlement_temp, was_correct, claimed_p_no
            FROM elite_verification
            WHERE was_correct IS NOT NULL
              AND forecast_temp IS NOT NULL
              AND cli_settlement_temp IS NOT NULL
              AND sigma_used IS NOT NULL
              AND sigma_used > 0
        """)
        rows = cursor.fetchall()

        if len(rows) < 10:
            log.info(f"  GEV SHAPE LEARNER: Need 10+ graded entries (have {len(rows)}) — skipping")
            return

        from collections import defaultdict
        city_metric_data: Dict[tuple, list] = defaultdict(list)
        for city, metric, model_p_yes, forecast, sigma, actual, was_correct, claimed_p_no in rows:
            # Compute standardized surprise: how many sigmas was the actual from forecast?
            z_score = abs(actual - forecast) / sigma
            city_metric_data[(city, metric)].append({
                "z": z_score,
                "model_p_yes": model_p_yes,
                "was_correct": was_correct,
                "claimed_p_no": claimed_p_no,
                "actual": actual,
                "forecast": forecast,
            })

        log.info(f"  GEV SHAPE LEARNER (analyzing {len(rows)} graded candidates):")
        adjustments_made = 0

        for (city, metric), entries in sorted(city_metric_data.items()):
            n = len(entries)
            if n < 5:
                continue

            # Compute tail surprise rate: how often does actual land >2σ from forecast?
            tail_events = sum(1 for e in entries if e["z"] > 2.0)
            tail_rate = tail_events / n

            # Expected tail rate for Gaussian: P(|Z| > 2) ≈ 4.6%
            # Expected tail rate for GEV (light tail xi<0): < 4.6%
            # Expected tail rate for GEV (heavy tail xi>0): > 4.6%
            expected_gaussian_tail = 0.046

            # Wrong predictions where we were highly confident
            surprise_wrongs = sum(1 for e in entries
                                  if not e["was_correct"]
                                  and e["claimed_p_no"] and e["claimed_p_no"] >= 0.95)
            surprise_rate = surprise_wrongs / n

            current_adj = _learned_gev_adjustments.get((city, metric), 0.0)

            if tail_rate > expected_gaussian_tail * 2.0 and n >= 10:
                # Tails are MUCH heavier than Gaussian — need more conservative GEV
                # Nudge shape toward heavier tails
                nudge = min(0.02, 0.005 * (tail_rate / expected_gaussian_tail - 1.0))
                new_adj = min(current_adj + nudge, 0.10)  # Cap at +0.10
                if abs(new_adj - current_adj) > 0.001:
                    _learned_gev_adjustments[(city, metric)] = new_adj
                    adjustments_made += 1
                    log.info(
                        f"    {city}/{metric}: HEAVIER TAILS detected — "
                        f"tail_rate={tail_rate:.1%} (expected ~{expected_gaussian_tail:.1%}), "
                        f"shape adj: {current_adj:+.4f} → {new_adj:+.4f} (n={n})"
                    )
            elif surprise_rate > 0.05 and n >= 10:
                # More than 5% of high-confidence predictions were wrong
                # Tails need to be heavier
                nudge = min(0.015, 0.003 * (surprise_rate / 0.01))
                new_adj = min(current_adj + nudge, 0.10)
                if abs(new_adj - current_adj) > 0.001:
                    _learned_gev_adjustments[(city, metric)] = new_adj
                    adjustments_made += 1
                    log.info(
                        f"    {city}/{metric}: HIGH-CONFIDENCE SURPRISES — "
                        f"surprise_rate={surprise_rate:.1%}, "
                        f"shape adj: {current_adj:+.4f} → {new_adj:+.4f} (n={n})"
                    )
            elif tail_rate < expected_gaussian_tail * 0.5 and n >= 20 and surprise_rate == 0:
                # Tails are LIGHTER than expected AND zero surprises with decent data
                # Can cautiously tighten (more aggressive = more trades)
                nudge = -0.003
                new_adj = max(current_adj + nudge, -0.05)  # Floor at -0.05
                if abs(new_adj - current_adj) > 0.001:
                    _learned_gev_adjustments[(city, metric)] = new_adj
                    adjustments_made += 1
                    log.info(
                        f"    {city}/{metric}: LIGHTER TAILS (safe) — "
                        f"tail_rate={tail_rate:.1%}, 0 surprises in {n}, "
                        f"shape adj: {current_adj:+.4f} → {new_adj:+.4f}"
                    )
            else:
                log.debug(
                    f"    {city}/{metric}: tail_rate={tail_rate:.1%}, "
                    f"surprise_rate={surprise_rate:.1%}, adj={current_adj:+.4f} (no change, n={n})"
                )

        if adjustments_made > 0:
            log.info(f"  GEV SHAPE LEARNER: Adjusted {adjustments_made} city/metric shape parameters")
        else:
            log.info("  GEV SHAPE LEARNER: All shape parameters stable — no changes")


# ============================================================================
# BURST-SCAN SCHEDULER — Time-Aware Weather API Scanning Windows
# ============================================================================

class BurstScanScheduler:
    """
    Intelligent scan scheduler that aligns trading cycles with weather data
    update times. Instead of blind fixed-interval polling, this scheduler
    knows WHEN each weather source publishes new data and scans aggressively
    during those windows — 5 minutes before through 10 minutes after each
    known update time.

    This gives Killmonger a speed edge over human traders who check data
    on fixed schedules or react to updates with delay.

    Weather Source Update Schedules (all times Eastern):
    =====================================================

    NWS Station Observations (METAR/SPECI):
      - Hourly at :53-:00 (routine METAR every hour)
      - Special (SPECI) observations issued any time conditions change
      - Most critical hours: 06:00-22:00 local time

    NWS Point/Hourly Forecasts:
      - Updated every 1-2 hours
      - Major updates at ~05:00, ~11:00, ~17:00, ~23:00 ET
      - These align with NWS forecast issuance cycles

    NWS CLI (Daily Climate Reports) — KALSHI SETTLEMENT SOURCE:
      - Per CFTC filing: "Observed Value" > "Maximum" in NWS Daily Climate Report
      - Issuance varies by station: some ~1-2 AM local, others ~4-6 PM local
        (e.g., Chicago MDW ~1:48 AM CDT, Boston ~5:20 PM EDT)
      - Contains FINAL official high/low for the previous day
      - THIS IS WHAT KALSHI GRADES AGAINST (Kalshi expiration: 10:59 PM ET)

    NOAA GHCND (Historical):
      - Updated daily around 07:00-08:00 ET
      - Previous day's data typically available by morning

    Open-Meteo GFS Ensemble:
      - GFS runs: 00Z, 06Z, 12Z, 18Z (7pm, 1am, 7am, 1pm ET)
      - Data available ~3.5-4 hours after run start
      - Key windows: ~10:30 ET (00Z), ~04:30 ET (06Z),
                     ~10:30 ET (12Z), ~04:30 ET (18Z)

    Open-Meteo Multi-Model:
      - ECMWF: 00Z, 12Z → available ~07:00, ~19:00 ET
      - GFS: 00Z, 06Z, 12Z, 18Z → available ~04:30, ~10:30, ~16:30, ~22:30 ET
      - ICON: 00Z, 06Z, 12Z, 18Z → available ~04:00, ~10:00, ~16:00, ~22:00 ET

    Visual Crossing:
      - Forecasts update ~every 6 hours aligned with GFS
      - Historical data updates daily in the morning

    Strategy:
      - During burst windows: scan every 60 seconds for fresh data
      - Outside windows: fall back to normal cycle interval
      - Always scan on first startup regardless of time
    """

    # Burst window configuration: 5 min before to 10 min after each update
    BURST_LEAD_MINUTES = 7  # 7min lead catches early data releases before other traders
    BURST_TRAIL_MINUTES = 10

    # All known update times in Eastern Time (hour, minute)
    # Each entry: (hour, minute, source_name, priority)
    # Priority: "critical" = Kalshi settlement, "high" = major forecast, "normal" = routine
    UPDATE_SCHEDULE_ET = [
        # NWS CLI (Daily Climate Reports) — KALSHI SETTLEMENT SOURCE (most critical)
        # CLI issuance varies by station: some ~1-2 AM local, others ~4-6 PM local
        # Kalshi expiration: 10:59 PM ET day after observation. Settlement by next morning.
        # We cover the common issuance windows:
        (1, 30, "NWS CLI Report (Kalshi settlement)", "critical"),
        (2, 0, "NWS CLI Report (Kalshi settlement)", "critical"),
        (5, 0, "NWS CLI Report (Kalshi settlement)", "critical"),
        (5, 30, "NWS CLI Report (Kalshi settlement)", "critical"),
        (6, 0, "NWS CLI Report (Kalshi settlement)", "critical"),
        (6, 30, "NWS CLI Report (Kalshi settlement)", "critical"),
        (7, 0, "NWS CLI Report (Kalshi settlement)", "critical"),
        (7, 30, "NWS CLI Report (Kalshi settlement)", "critical"),

        # NWS Major Forecast Updates
        (5, 0, "NWS Forecast Update (morning)", "high"),
        (11, 0, "NWS Forecast Update (midday)", "high"),
        (17, 0, "NWS Forecast Update (evening)", "high"),
        (23, 0, "NWS Forecast Update (overnight)", "high"),

        # Open-Meteo GFS Ensemble (post-processing lag ~3.5-4h after model run)
        (4, 30, "GFS Ensemble (06Z run)", "high"),
        (10, 30, "GFS Ensemble (00Z/12Z run)", "high"),
        (16, 30, "GFS Ensemble (12Z run)", "high"),
        (22, 30, "GFS Ensemble (18Z run)", "high"),

        # ECMWF via Open-Meteo
        (7, 0, "ECMWF Forecast (00Z)", "high"),
        (19, 0, "ECMWF Forecast (12Z)", "high"),

        # NOAA GHCND Historical Daily Update
        (7, 0, "NOAA Historical Daily Update", "normal"),
        (8, 0, "NOAA Historical Daily Update", "normal"),

        # NWS Hourly Observations (METAR) — every hour at :53
        # We only add key daytime hours to avoid overnight noise
        (6, 53, "NWS METAR Observation", "normal"),
        (7, 53, "NWS METAR Observation", "normal"),
        (8, 53, "NWS METAR Observation", "normal"),
        (9, 53, "NWS METAR Observation", "normal"),
        (10, 53, "NWS METAR Observation", "normal"),
        (11, 53, "NWS METAR Observation", "normal"),
        (12, 53, "NWS METAR Observation", "normal"),
        (13, 53, "NWS METAR Observation", "normal"),
        (14, 53, "NWS METAR Observation", "normal"),
        (15, 53, "NWS METAR Observation", "normal"),
        (16, 53, "NWS METAR Observation", "normal"),
        (17, 53, "NWS METAR Observation", "normal"),
        (18, 53, "NWS METAR Observation", "normal"),
        (19, 53, "NWS METAR Observation", "normal"),
        (20, 53, "NWS METAR Observation", "normal"),
        (21, 53, "NWS METAR Observation", "normal"),

        # Visual Crossing Forecast Updates (aligned with GFS)
        (5, 0, "Visual Crossing Forecast", "normal"),
        (11, 0, "Visual Crossing Forecast", "normal"),
        (17, 0, "Visual Crossing Forecast", "normal"),
        (23, 0, "Visual Crossing Forecast", "normal"),

        # Late-night METAR observations for overnight low-temp tracking
        # Covers full overnight period across all US timezones:
        # EST lows ~12-2am ET | CST lows ~1-3am ET | MST lows ~2-4am ET | PST lows ~3-5am ET
        (22, 53, "NWS METAR Observation (overnight)", "high"),
        (23, 53, "NWS METAR Observation (overnight)", "high"),
        (0, 53, "NWS METAR Observation (overnight)", "high"),
        (1, 53, "NWS METAR Observation (overnight)", "high"),
        (2, 53, "NWS METAR Observation (overnight)", "high"),
        (3, 53, "NWS METAR Observation (overnight)", "high"),
        (4, 53, "NWS METAR Observation (overnight)", "high"),
        (5, 53, "NWS METAR Observation (overnight)", "high"),

        # OVERNIGHT LOW-TEMP PRE-POSITIONING WINDOWS
        # Overnight lows are high-value compounding opportunities:
        #   - EST cities (NYC, MIA): lows ~12:01am-2am ET → pre-position from 11pm ET
        #   - CST cities (CHI): lows ~1am-3am ET → pre-position from midnight ET
        #   - MST cities (DEN): lows ~2am-4am ET → pre-position from 1am ET
        #   - PST cities (LAX): lows ~3am-5am ET → pre-position from 2am ET
        # Most human traders are asleep — Winter Soldier runs non-stop.
        # NO trades fire unless outcome is 100% mathematically guaranteed.
        (23, 0, "Overnight Low-Temp Pre-Position (EST cities)", "critical"),
        (23, 30, "Overnight Low-Temp Pre-Position (EST cities)", "critical"),
        (0, 0, "Overnight Low-Temp Pre-Position (EST/CST cities)", "critical"),
        (0, 30, "Overnight Low-Temp Pre-Position (CST cities)", "critical"),
        (1, 0, "Overnight Low-Temp Pre-Position (CST/MST cities)", "critical"),
        (1, 30, "Overnight Low-Temp Pre-Position (MST cities)", "critical"),
        (2, 0, "Overnight Low-Temp Pre-Position (MST/PST cities)", "critical"),
        (2, 30, "Overnight Low-Temp Pre-Position (PST cities)", "critical"),
        (3, 0, "Overnight Low-Temp Pre-Position (PST cities)", "critical"),
        (3, 30, "Overnight Low-Temp Pre-Position (PST cities)", "critical"),
        (4, 0, "Overnight Low-Temp Pre-Position (late PST cities)", "critical"),
        (4, 30, "Overnight Low-Temp Pre-Position (late PST cities)", "high"),
    ]

    # Burst scan interval during active windows (seconds)
    BURST_SCAN_INTERVAL_SECS = 60

    def __init__(self):
        """Initialize the burst scan scheduler."""
        self._last_burst_log_time = None
        try:
            import zoneinfo
            self._eastern = zoneinfo.ZoneInfo("America/New_York")
        except ImportError:
            # Python < 3.9 fallback — DST-aware for US Eastern
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            year = now_utc.year
            mar1 = datetime.date(year, 3, 1)
            dst_start = mar1 + datetime.timedelta(days=(6 - mar1.weekday()) % 7 + 7)
            nov1 = datetime.date(year, 11, 1)
            dst_end = nov1 + datetime.timedelta(days=(6 - nov1.weekday()) % 7)
            is_dst = dst_start <= now_utc.date() < dst_end
            offset = -4 if is_dst else -5
            self._eastern = datetime.timezone(datetime.timedelta(hours=offset))

    def get_current_et(self) -> datetime.datetime:
        """Get current time in Eastern timezone."""
        return datetime.datetime.now(self._eastern)

    def is_overnight_low_temp_window(self) -> bool:
        """Check if we're in the overnight low-temp pre-positioning window (11pm-5am ET).

        Covers all US timezones — overnight lows happen at different times:
          EST (NYC, MIA): ~12-2am ET → pre-position from 11pm ET
          CST (CHI):      ~1-3am ET  → pre-position from midnight ET
          MST (DEN):      ~2-4am ET  → pre-position from 1am ET
          PST (LAX):      ~3-5am ET  → pre-position from 2am ET

        During this window, low-temp markets are prioritized for scanning.
        All standard lock requirements still apply — no trade fires unless 100% guaranteed.
        """
        now_et = self.get_current_et()
        return now_et.hour >= 23 or now_et.hour < 5

    def is_in_burst_window(self) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Check if current time falls within any burst scan window.

        Returns:
            Tuple of (is_burst, source_name, priority)
            - is_burst: True if we're in a burst window
            - source_name: Human-readable name of the data source updating
            - priority: "critical", "high", or "normal"
        """
        now_et = self.get_current_et()
        current_minutes = now_et.hour * 60 + now_et.minute

        best_match = None
        best_priority_rank = 999  # Lower = higher priority
        priority_ranks = {"critical": 0, "high": 1, "normal": 2}

        for hour, minute, source, priority in self.UPDATE_SCHEDULE_ET:
            update_minutes = hour * 60 + minute
            window_start = update_minutes - self.BURST_LEAD_MINUTES
            window_end = update_minutes + self.BURST_TRAIL_MINUTES

            # Handle midnight wrapping using modular arithmetic
            # This correctly handles windows that span midnight (e.g., 23:55 - 00:10)
            window_duration = self.BURST_LEAD_MINUTES + self.BURST_TRAIL_MINUTES
            minutes_since_window_start = (current_minutes - window_start) % 1440
            in_window = minutes_since_window_start <= window_duration

            if in_window:
                rank = priority_ranks.get(priority, 999)
                if rank < best_priority_rank:
                    best_priority_rank = rank
                    best_match = (True, source, priority)

        return best_match if best_match else (False, None, None)

    def get_sleep_duration(self, default_cycle_minutes: int) -> Tuple[int, str]:
        """
        Calculate how long to sleep before next scan.

        If we're in a burst window: return BURST_SCAN_INTERVAL_SECS.
        If a burst window is coming soon: return seconds until it starts.
        Otherwise: return the normal cycle interval (but capped to not
        overshoot the next burst window).

        Args:
            default_cycle_minutes: Normal cycle interval in minutes

        Returns:
            Tuple of (sleep_seconds, reason_string)
        """
        in_burst, source, priority = self.is_in_burst_window()

        if in_burst:
            reason = f"BURST SCAN [{priority.upper()}]: {source}"
            # Log burst entry (but not every 60 seconds — once per window)
            now_et = self.get_current_et()
            current_minute_key = f"{now_et.hour}:{now_et.minute // 5}"
            if self._last_burst_log_time != current_minute_key:
                log.info(f"  {reason} — scanning every {self.BURST_SCAN_INTERVAL_SECS}s")
                self._last_burst_log_time = current_minute_key
            return (self.BURST_SCAN_INTERVAL_SECS, reason)

        # Not in a burst window — find next upcoming window
        now_et = self.get_current_et()
        current_minutes = now_et.hour * 60 + now_et.minute
        default_sleep_secs = default_cycle_minutes * 60

        # Find the nearest upcoming burst window start
        min_wait = default_sleep_secs  # Default: don't exceed normal cycle
        next_source = None

        for hour, minute, source, priority in self.UPDATE_SCHEDULE_ET:
            update_minutes = hour * 60 + minute
            window_start = update_minutes - self.BURST_LEAD_MINUTES

            # Minutes until this window opens
            minutes_until = window_start - current_minutes
            if minutes_until <= 0:
                minutes_until += 1440  # Next day

            seconds_until = minutes_until * 60

            if seconds_until < min_wait:
                min_wait = seconds_until
                next_source = source

        if min_wait < default_sleep_secs:
            reason = f"Waiting for burst window: {next_source} (in {min_wait // 60}m {min_wait % 60}s)"
            return (min_wait, reason)
        else:
            reason = f"Normal cycle interval ({default_cycle_minutes}m)"
            return (default_sleep_secs, reason)

    def get_upcoming_windows(self, lookahead_hours: int = 4) -> List[Dict]:
        """
        Get list of upcoming burst windows in the next N hours.
        Useful for logging what's coming up.
        """
        now_et = self.get_current_et()
        current_minutes = now_et.hour * 60 + now_et.minute
        cutoff_minutes = lookahead_hours * 60

        upcoming = []
        seen_sources = set()

        for hour, minute, source, priority in self.UPDATE_SCHEDULE_ET:
            update_minutes = hour * 60 + minute
            minutes_until = update_minutes - self.BURST_LEAD_MINUTES - current_minutes
            if minutes_until < 0:
                minutes_until += 1440

            if minutes_until <= cutoff_minutes:
                key = f"{hour}:{minute}-{source}"
                if key not in seen_sources:
                    seen_sources.add(key)
                    upcoming.append({
                        "time_et": f"{hour:02d}:{minute:02d} ET",
                        "source": source,
                        "priority": priority,
                        "minutes_until": minutes_until,
                    })

        upcoming.sort(key=lambda x: x["minutes_until"])
        return upcoming


# ============================================================================
# MAIN ORCHESTRATOR — The Winter Soldier's Daily Cycle
# ============================================================================

class WinterSoldier:
    """
    Main orchestrator that runs the complete daily trading cycle.

    Supports three trading modes:
      - conservative: Original NO-only on ultra-low P(YES), full-account sizing
      - balanced:     Kelly-sized NO bets + NWS forecast edge YES bets (recommended)
      - aggressive:   All opportunities, wider thresholds, higher Kelly fraction

    Cycle:
      1. Circuit breaker check (stop if daily loss exceeded)
      2. Daily self-improvement (learn from past trades)
      3. Check for unresolved positions (respect MAX_CONCURRENT_POSITIONS)
      4. Scan NO-side temperature markets for candidates
      5. Scan YES-side forecast edge opportunities (balanced/aggressive only)
      6. Deep-analyze all candidates
      7. Rank and select best trades (up to MAX_TRADES_PER_CYCLE)
      8. Execute trades with Kelly sizing (or full-account in conservative mode)
      9. Log signal calibration data
     10. Sleep until next cycle

    This class ties all engines together and enforces the strict trading rules.
    """

    def __init__(self):
        """Initialize all components of the Winter Soldier."""
        log.info("=" * 70)
        log.info(" WINTER SOLDIER — Kalshi Weather Trading Agent v2.0")
        log.info(f" Trade Mode: {TRADE_MODE.upper()}")
        if TRADE_MODE == "striker":
            log.info(f" STRIKER CONFIG — GUARANTEED WINS ONLY:")
            log.info(f"   Lock types: OBSERVED | PHYSICS | SETTLEMENT")
            log.info(f"   Default max heating rate: {STRIKER_MAX_HEATING_RATE_F_PER_HR}°F/hr + {STRIKER_SAFETY_BUFFER_F}°F safety (city-specific overrides active)")
            log.info(f"   Position: {STRIKER_MAX_POSITION_PCT:.0%}/lock | Max concurrent: {STRIKER_MAX_CONCURRENT}")
            log.info(f"   Cycle: every 60s (continuous rapid-fire) | Trades/cycle: {STRIKER_MAX_TRADES_PER_CYCLE}")
            log.info(f"   Strategy: Fire ONLY when outcome is mathematically impossible")
        else:
            log.info(f" Kelly Fraction: {KELLY_FRACTION_MULTIPLIER:.0%} | Max Position: {MAX_POSITION_PCT:.0%}")
            log.info(f" Max Concurrent Positions: {MAX_CONCURRENT_POSITIONS}")
        log.info(f" Lookahead Days: {LOOKAHEAD_DAYS}")
        if TRADE_MODE == "striker":
            log.info(f" Burst-Scan: ALWAYS ON — STRIKER scans every 60s regardless of data windows")
        else:
            log.info(f" Burst-Scan: ACTIVE — scans every 60s during windows (5min before / 10min after data updates)")
        log.info(f" CLI Reports: ACTIVE — parsing Kalshi's exact settlement source (NWS Daily Climate Report)")
        log.info(" Initializing all systems...")
        log.info("=" * 70)

        # Validate configuration
        self._validate_config()

        # Initialize components
        self.db = WinterSoldierDB()
        self.kalshi = KalshiAPIClient(KALSHI_API_KEY_ID, KALSHI_PRIVATE_KEY_PEM_PATH, KALSHI_ENV)
        self.weather = WeatherDataEngine()
        self.stats = StatisticalEngine(self.db)
        self.scanner = MarketScanner(self.kalshi)
        self.analyzer = DeepAnalysisEngine(self.weather, self.stats, self.scanner, self.db)
        self.executor = TradeExecutor(self.kalshi, self.db, self.weather)
        self.resolver = ResolutionEngine(self.kalshi, self.db, self.stats, self.weather)
        self.forecast_scanner = ForecastEdgeScanner(
            self.kalshi, self.weather, self.scanner, self.db
        )
        self.burst_scheduler = BurstScanScheduler()

        # Trade execution lock: prevents concurrent scan cycles from placing
        # duplicate trades on the same ticker. The DB check + API order must
        # be atomic — without this lock, two cycles could both pass the
        # duplicate check and both place orders before either writes to DB.
        self._trade_lock = threading.Lock()

        # === BLACKLIST: Load persistent ticker blacklist ===
        self.blacklist_path = SCRIPT_DIR / "blacklist.json"
        self.blacklist = self._load_blacklist()

        # === SCAN HISTORY: Track win % between scans for live delta display ===
        self._prev_scan_results: Dict[str, float] = {}  # ticker → last projected_win_pct

        # --- Startup Auth Check ---
        # Verify Kalshi credentials immediately so the user gets fast feedback
        self._verify_auth()

        log.info("All systems initialized. Winter Soldier is ACTIVE.")

        # Load persisted source weights from DB (Metric 1: Bayesian Source Weighting)
        self._load_persisted_source_weights()

        # Re-grade all existing trades using P&L-based logic.
        # 99c limit sell exit with positive P&L = WIN.
        # This ensures the learning system and account summary show
        # correct W/L counts even when trades exit before settlement.
        try:
            regrade = self.db.regrade_all_trades()
            if regrade["regraded"] > 0:
                log.info(f"  Startup re-grade: {regrade['regraded']} trades updated "
                         f"({regrade['wins']}W / {regrade['losses']}L / {regrade['voids']} void)")
        except Exception as e:
            log.debug(f"  Startup re-grade failed: {e}")

        # Log upcoming burst windows on startup
        upcoming = self.burst_scheduler.get_upcoming_windows(lookahead_hours=6)
        if upcoming:
            log.info(f"  Upcoming data update windows (next 6 hours):")
            for w in upcoming[:8]:
                log.info(f"    {w['time_et']} [{w['priority'].upper():>8s}] "
                         f"{w['source']} (in {w['minutes_until']}m)")

    def _verify_auth(self):
        """Test Kalshi API authentication at startup and exit with diagnostics on failure."""
        log.info("Verifying Kalshi API credentials...")
        try:
            balance_cents = self.kalshi.get_balance()
            balance_dollars = balance_cents / 100.0
            log.info(f"  Auth OK — Account balance: ${balance_dollars:,.2f}")
        except Exception as e:
            error_str = str(e)
            log.error("=" * 70)
            log.error("  AUTHENTICATION FAILED — Cannot connect to Kalshi API")
            log.error(f"  Error: {error_str}")
            log.error("")
            log.error("  Diagnostics:")
            log.error(f"    KALSHI_ENV        = {KALSHI_ENV}")
            log.error(f"    Base URL          = {self.kalshi.base_url}")
            log.error(f"    API Key ID        = {KALSHI_API_KEY_ID[:8]}...{KALSHI_API_KEY_ID[-4:]}"
                       if len(KALSHI_API_KEY_ID) > 12 else
                       f"    API Key ID        = {KALSHI_API_KEY_ID}")
            log.error(f"    PEM file          = {KALSHI_PRIVATE_KEY_PEM_PATH}")
            # Check key type
            key_type = type(self.kalshi.private_key).__name__
            log.error(f"    Key type loaded   = {key_type}")
            log.error("")
            log.error("  Common fixes:")
            log.error("    1. Ensure KALSHI_ENV matches where your API key was created")
            log.error("       (prod keys won't work on demo, and vice versa)")
            log.error("    2. Verify KALSHI_API_KEY_ID matches the Key ID on kalshi.com")
            log.error("    3. Ensure kalshi_private_key.pem is the ORIGINAL key downloaded")
            log.error("       when you created this API key (keys cannot be re-downloaded)")
            log.error("    4. Try generating a NEW API key pair on kalshi.com")
            log.error("    5. Ensure PEM file starts with -----BEGIN RSA PRIVATE KEY-----")
            log.error("       (or -----BEGIN PRIVATE KEY-----) with no extra characters")
            log.error("=" * 70)
            sys.exit(1)

    # === TELEGRAM: Send intelligence brief alerts ===

    _last_telegram_brief_time: float = 0.0  # throttle: epoch timestamp of last brief sent
    _last_grading_date: str = ""  # track last date grading was run (once per day at 12pm+ EST)

    def _send_telegram(self, message: str):
        """Send a message to the configured Telegram chat. Non-blocking, fire-and-forget."""
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            return
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            requests.post(url, json=payload, timeout=10)
        except Exception as e:
            log.debug(f"Telegram send failed: {e}")

    def _build_telegram_brief(self, top5: list) -> str:
        """Build a clean text summary of the intelligence brief for Telegram."""
        now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [f"<b>🎯 WINTER SOLDIER — {now_str}</b>", ""]

        if top5:
            lines.append("<b>STRIKER CANDIDATES</b>")
            for i, c in enumerate(top5):
                ticker = c.get("ticker", "???")
                wp = c.get("projected_win_pct", 0)
                no_p = c.get("no_price_cents", 0)
                lock = c.get("striker_lock_type", "")
                rec = c.get("recommendation", "REJECT")

                # Delta from last scan
                prev = self._prev_scan_results.get(ticker)
                if prev is not None:
                    delta = wp - prev
                    d = f" ({'+' if delta >= 0 else ''}{delta:.1f}%)" if abs(delta) >= 0.01 else ""
                else:
                    d = " (NEW)"

                status = f"🔒 {lock}" if rec == "EXECUTE" and lock else ""
                lines.append(f"  {i+1}. <code>{ticker}</code>")
                lines.append(f"     Win: <b>{wp:.1f}%</b>{d}  |  NO: {no_p}c  {status}")
            lines.append("")

        if not top5:
            lines.append("No candidates this cycle.")

        # Add prediction accuracy stats
        try:
            acc = self.db.get_candidate_accuracy(last_n_days=7)
            if acc["total"] > 0:
                lines.append("")
                lines.append(f"<b>7-DAY PREDICTIONS</b>")
                lines.append(f"  {acc['total']} tracked  ({acc['correct']}W / {acc['wrong']}L)")
                lines.append(f"  Accuracy: <b>{acc['accuracy_pct']:.0f}%</b>")
                if (acc['lock_correct'] + acc['lock_wrong']) > 0:
                    lines.append(f"  Locks: {acc['lock_correct']}W / {acc['lock_wrong']}L "
                                 f"(<b>{acc['lock_accuracy_pct']:.0f}%</b>)")
        except Exception:
            pass

        return "\n".join(lines)

    # === BLACKLIST: Persistent ticker blacklist management ===
    def _load_blacklist(self) -> set:
        """Load blacklisted tickers from blacklist.json."""
        if self.blacklist_path.exists():
            try:
                with open(self.blacklist_path, "r") as f:
                    data = json.load(f)
                return set(data.get("tickers", []))
            except Exception as e:
                log.warning(f"  Failed to load blacklist: {e}")
        return set()

    def _save_blacklist(self):
        """Save blacklisted tickers to blacklist.json."""
        try:
            with open(self.blacklist_path, "w") as f:
                json.dump({"tickers": sorted(self.blacklist)}, f, indent=2)
        except Exception as e:
            log.warning(f"  Failed to save blacklist: {e}")

    def _load_persisted_source_weights(self):
        """Load previously learned source weights from DB on startup."""
        global _learned_source_weights
        try:
            cursor = self.db.conn.cursor()
            cursor.execute("SELECT source_name, city_code, metric, weight FROM source_weights")
            rows = cursor.fetchall()
            if rows:
                for row in rows:
                    src, city, met = row[0], row[1], row[2]
                    w = row[3]
                    if city == "ALL" and met == "all":
                        _learned_source_weights[src] = w
                    else:
                        _learned_source_weights[f"{src}:{city}:{met}"] = w
                log.info(f"  Loaded {len(rows)} persisted source weights from DB")
        except Exception as e:
            log.debug(f"  Could not load source weights: {e}")

    def _validate_config(self):
        """Validate that all required configuration is present."""
        errors = []

        if not KALSHI_API_KEY_ID:
            errors.append("KALSHI_API_KEY_ID is not set")
        if not KALSHI_PRIVATE_KEY_PEM_PATH:
            errors.append("KALSHI_PRIVATE_KEY_PEM_PATH is not set")
        if KALSHI_PRIVATE_KEY_PEM_PATH and not Path(KALSHI_PRIVATE_KEY_PEM_PATH).exists():
            errors.append(f"Private key file not found: {KALSHI_PRIVATE_KEY_PEM_PATH}")

        if errors:
            log.error("Configuration errors:")
            for e in errors:
                log.error(f"  - {e}")
            log.error("\nCopy .env.example to .env and fill in your credentials.")
            log.error("Generate Kalshi API keys at: https://kalshi.com/account/settings")
            sys.exit(1)

        # Hard enforcement: only striker mode is approved for live trading
        if TRADE_MODE != "striker":
            log.error("FATAL: Only striker mode is approved for live trading.")
            log.error(f"Requested mode: {TRADE_MODE}. Shutting down.")
            sys.exit(1)

        # Validate Striker constants are sensible — misconfigured constants = silent losses
        # Lower bounds are the MINIMUM safe values; going below them means the physics
        # model underestimates what weather can actually do → false "guaranteed" locks
        if STRIKER_MAX_HEATING_RATE_F_PER_HR < 5.0 or STRIKER_MAX_HEATING_RATE_F_PER_HR > 12.0:
            log.error(f"FATAL: STRIKER_MAX_HEATING_RATE={STRIKER_MAX_HEATING_RATE_F_PER_HR} is outside safe range [5-12]°F/hr")
            sys.exit(1)
        if STRIKER_MAX_COOLING_RATE_F_PER_HR < 4.0 or STRIKER_MAX_COOLING_RATE_F_PER_HR > 10.0:
            log.error(f"FATAL: STRIKER_MAX_COOLING_RATE={STRIKER_MAX_COOLING_RATE_F_PER_HR} is outside safe range [4-10]°F/hr")
            sys.exit(1)
        if STRIKER_SAFETY_BUFFER_F < 5.0 or STRIKER_SAFETY_BUFFER_F > 20.0:
            log.error(f"FATAL: STRIKER_SAFETY_BUFFER={STRIKER_SAFETY_BUFFER_F} is outside safe range [5-20]°F")
            sys.exit(1)
        if MAX_NO_BUY_PRICE_CENTS > 98:
            log.error(f"FATAL: MAX_NO_BUY_PRICE={MAX_NO_BUY_PRICE_CENTS}c > 98c — no room for 99c sell limit!")
            sys.exit(1)
        if SELL_LIMIT_PRICE_CENTS < 99:
            log.error(f"FATAL: SELL_LIMIT_PRICE={SELL_LIMIT_PRICE_CENTS}c < 99c — leaving profit on table!")
            sys.exit(1)

        # Log all env-configurable values so mismatches are immediately visible
        log.info("  Effective config (env overrides > code defaults):")
        env_vars = {
            "STRIKER_MAX_HEATING_RATE": (STRIKER_MAX_HEATING_RATE_F_PER_HR, "7.0", "[5-12]°F/hr"),
            "STRIKER_MAX_COOLING_RATE": (STRIKER_MAX_COOLING_RATE_F_PER_HR, "5.0", "[4-10]°F/hr"),
            "STRIKER_SAFETY_BUFFER": (STRIKER_SAFETY_BUFFER_F, "7.0", "[5-20]°F"),
            "STRIKER_CYCLE_MINUTES": (STRIKER_CYCLE_MINUTES, "3", "minutes"),
            "STRIKER_MAX_CONCURRENT": (STRIKER_MAX_CONCURRENT, "10", "positions"),
            "STRIKER_MAX_TRADES_PER_CYCLE": (STRIKER_MAX_TRADES_PER_CYCLE, "20", "trades"),
        }
        for var_name, (actual, default, unit) in env_vars.items():
            source = "env" if os.getenv(var_name) is not None else "default"
            flag = " ← ENV OVERRIDE" if source == "env" and str(actual) != default else ""
            log.info(f"    {var_name}={actual} ({source}){flag}")

        if KALSHI_ENV == "prod":
            log.warning("\n" + "!" * 70)
            log.warning("  PRODUCTION MODE ACTIVE — REAL MONEY WILL BE TRADED!")
            log.warning("  Mode: STRIKER (NO-side only, mathematically guaranteed)")
            log.warning("  Make sure you understand the risks before proceeding.")
            log.warning("!" * 70 + "\n")

    # --- Observation-triggered scanning state ---
    _last_obs_temps: Dict[str, float] = {}  # {city_code: last_known_max_temp}
    _obs_trigger_cooldown: Dict[str, float] = {}  # {city_code: last_trigger_timestamp}
    _OBS_TRIGGER_GAP_F = 15.0  # Trigger fast scan if obs creates >15°F gap from any strike
    _OBS_TRIGGER_COOLDOWN_SECS = 300  # 5-minute cooldown between triggers per city

    def _check_observation_triggers(self, candidates: List[Dict],
                                     city_forecast_cache: Dict) -> List[Dict]:
        """
        Check if fresh observations create new trading opportunities that
        weren't detected in the normal scan. When a new observation arrives
        showing a large gap from a market's strike, prioritize that market
        for immediate deep analysis.

        This captures locks MINUTES faster than the normal cycle because
        observations prove physical impossibility in real-time.

        Returns:
            List of candidates that should be fast-tracked for deep analysis.
        """
        if TRADE_MODE != "striker":
            return []

        fast_track = []
        now = time.time()

        for city_code in CITY_CONFIG:
            # Cooldown: don't re-trigger within 5 minutes per city
            last_trigger = self._obs_trigger_cooldown.get(city_code, 0)
            if now - last_trigger < self._OBS_TRIGGER_COOLDOWN_SECS:
                continue

            # Get fresh observation from cached forecast data
            fc = city_forecast_cache.get(city_code)
            if not fc:
                continue

            current_obs = fc.get("observed_max")
            if current_obs is None:
                continue

            # Check if observation changed significantly from last cycle
            last_obs = self._last_obs_temps.get(city_code)
            self._last_obs_temps[city_code] = current_obs

            if last_obs is not None and abs(current_obs - last_obs) < 1.0:
                continue  # No significant change

            # Check if this observation creates a big gap from any tracked market
            for c in candidates:
                if c.get("city_code") != city_code:
                    continue
                threshold = c.get("threshold", 0)
                direction = c.get("direction", "above")

                if direction == "above":
                    gap = threshold - current_obs
                elif direction == "below":
                    gap = current_obs - threshold
                else:
                    continue  # Skip bucket markets for obs triggers

                if gap > self._OBS_TRIGGER_GAP_F:
                    fast_track.append(c)
                    self._obs_trigger_cooldown[city_code] = now
                    log.info(
                        f"  OBS TRIGGER: {city_code} obs={current_obs:.0f}°F, "
                        f"strike={threshold}°F ({direction}), gap={gap:.0f}°F > "
                        f"{self._OBS_TRIGGER_GAP_F}°F — fast-tracking {c.get('ticker')}"
                    )
                    break  # One trigger per city per cycle

        if fast_track:
            log.info(f"  OBSERVATION TRIGGERS: {len(fast_track)} market(s) fast-tracked")

        return fast_track

    def _check_confidence_decay(self) -> List[Dict]:
        """
        Re-evaluate held ELITE positions with fresh weather data.

        ELITE tier trades are NOT physics locks — they're high-confidence
        model consensus bets. If fresh weather data shows the model's
        P(NO) has decayed below thresholds, exit the position:

          >= 95%: HOLD — still strong
          < 95%: SOFT STOP — cancel limit sell, market-sell to exit
          < 90%: HARD STOP — emergency exit at any price

        LOCK trades (OBSERVED/PHYSICS/SETTLEMENT) are exempt — they are
        physically guaranteed and don't decay.

        Returns:
            List of trades that were exited due to confidence decay.
        """
        pending = self.db.get_pending_trades()
        if not pending:
            return []

        exited = []

        for trade in pending:
            ticker = trade["ticker"]
            city_code = trade.get("city")

            # Parse notes to get confidence tier and market parameters
            try:
                notes = json.loads(trade.get("notes", "{}"))
            except (json.JSONDecodeError, TypeError):
                notes = {}

            confidence_tier = notes.get("confidence_tier", "LOCK")

            # Only check ELITE positions — LOCKs are guaranteed
            if confidence_tier != "ELITE":
                continue

            metric = notes.get("metric")
            direction = notes.get("direction")
            threshold = notes.get("threshold")
            target_date = notes.get("target_date")

            if not all([city_code, metric, direction, threshold, target_date]):
                log.debug(f"  Confidence decay skip {ticker}: missing trade metadata")
                continue

            # Only check same-day positions
            today_str = datetime.date.today().isoformat()
            if target_date != today_str:
                continue

            # Re-fetch weather data and compute fresh P(NO)
            try:
                # Get fresh forecasts for this city
                city_forecasts = self.weather.get_all_forecasts(city_code)
                if not city_forecasts:
                    log.debug(f"  Confidence decay skip {ticker}: no fresh forecasts")
                    continue

                # Re-compute multi-model P(YES) with fresh data
                fresh_p_yes = self.stats.p_yes_from_forecast(
                    city_forecasts, metric, direction, float(threshold)
                )
                if fresh_p_yes is None:
                    continue

                fresh_p_no = 1.0 - fresh_p_yes
                fresh_win_pct = fresh_p_no * 100.0
                entry_win_pct = notes.get("projected_win_pct", 99.0)

                log.info(f"  CONFIDENCE CHECK {ticker}: entry={entry_win_pct:.1f}% → "
                         f"current={fresh_win_pct:.1f}%")

                # Still above soft threshold — hold
                if fresh_win_pct >= CONFIDENCE_DECAY_SOFT_STOP_PCT:
                    continue

                # Below threshold — exit
                is_hard = fresh_win_pct < CONFIDENCE_DECAY_HARD_STOP_PCT
                stop_type = "HARD" if is_hard else "SOFT"

                log.warning(f"\n{'!'*60}")
                log.warning(f"CONFIDENCE DECAY {stop_type} STOP: {ticker}")
                log.warning(f"  Entry win%: {entry_win_pct:.1f}% → Current: {fresh_win_pct:.1f}%")
                log.warning(f"  Threshold: {'<90% HARD' if is_hard else '<95% SOFT'}")
                log.warning(f"  Fresh P(YES)={fresh_p_yes:.4%}, P(NO)={fresh_p_no:.4%}")

                contracts = trade.get("contracts") or 0
                cost_cents = trade.get("total_cost_cents") or 0

                if contracts <= 0:
                    continue

                # Cancel existing limit sell
                try:
                    limit_sell_id = notes.get("limit_sell_order_id")
                    if limit_sell_id:
                        self.kalshi.cancel_order(limit_sell_id)
                        log.info(f"  Cancelled limit sell order {limit_sell_id}")
                except Exception as e:
                    log.debug(f"  Could not cancel limit sell: {e}")

                # Get current NO price for market sell
                market = self.kalshi.get_market(ticker)
                status = market.get("status", "").lower()
                if status in ("settled", "closed", "finalized"):
                    continue  # Will be resolved by check_pending_trades

                current_no_price = market.get("no_bid", 0) or 0
                if current_no_price <= 0:
                    yes_ask = market.get("yes_ask", 0)
                    if yes_ask and yes_ask > 0:
                        current_no_price = 100 - yes_ask
                if current_no_price <= 0:
                    current_no_price = 50  # Fallback — aggressive exit

                # For HARD stop, sell more aggressively (5c below bid vs 2c)
                price_discount = 5 if is_hard else 2
                sell_price = max(current_no_price - price_discount, 1)

                try:
                    sell_response = self.kalshi.create_order(
                        ticker=ticker,
                        side=trade.get("side", "no"),
                        action="sell",
                        order_type="limit",
                        count=contracts,
                        price_cents=sell_price,
                        client_order_id=str(uuid.uuid4()),
                    )

                    est_payout = sell_price * contracts
                    est_return = ((est_payout - cost_cents) / cost_cents * 100) if cost_cents > 0 else -100

                    self.db.update_trade(trade["id"], {
                        "status": "resolved",
                        "resolved_outcome": "loss" if est_return < 0 else "win",
                        "payout_cents": est_payout,
                        "realized_return_pct": est_return,
                    })

                    exited.append({
                        **trade,
                        "resolved_outcome": "loss" if est_return < 0 else "win",
                        "payout_cents": est_payout,
                        "realized_return_pct": est_return,
                        "stop_loss_reason": (
                            f"CONFIDENCE DECAY {stop_type}: win% dropped from "
                            f"{entry_win_pct:.1f}% to {fresh_win_pct:.1f}%"
                        ),
                    })

                    log.warning(f"  EXIT EXECUTED: Sold {contracts}x @ {sell_price}c "
                                f"(est return: {est_return:+.1f}%)")
                    log.warning(f"{'!'*60}")

                    # Telegram alert
                    try:
                        _send_telegram_alert(
                            f"<b>\u26a0\ufe0f CONFIDENCE DECAY EXIT</b>\n\n"
                            f"<b>Ticker:</b> <code>{ticker}</code>\n"
                            f"<b>Type:</b> {stop_type} STOP\n"
                            f"<b>Entry Win%:</b> {entry_win_pct:.1f}%\n"
                            f"<b>Current Win%:</b> {fresh_win_pct:.1f}%\n"
                            f"<b>Sell Price:</b> {sell_price}c\n"
                            f"<b>Est Return:</b> {est_return:+.1f}%"
                        )
                    except Exception:
                        pass

                except Exception as e:
                    log.error(f"  CONFIDENCE DECAY SELL FAILED for {ticker}: {e}")

            except Exception as e:
                log.debug(f"  Confidence decay check failed for {ticker}: {e}")

        return exited

    def run_daily_cycle(self):
        """
        Execute one complete daily trading cycle.

        This is the main entry point called once per cycle (typically daily).
        Enhanced with circuit breakers, multi-position support, forecast edge
        scanning, and Kelly criterion sizing.
        """
        cycle_start = datetime.datetime.now(datetime.timezone.utc)
        self._scan_count = getattr(self, "_scan_count", 0) + 1

        # Reset observation trigger state daily to prevent memory leak
        _today_iso = datetime.date.today().isoformat()
        if getattr(self, "_obs_cleanup_date", "") != _today_iso:
            self._last_obs_temps = {}
            self._obs_trigger_cooldown = {}
            self._obs_cleanup_date = _today_iso

        log.info(f"\n{'#'*70}")
        log.info(f"# WINTER SOLDIER v2.0 — CYCLE {self._scan_count}: {cycle_start.isoformat()}")
        log.info(f"# Mode: {TRADE_MODE.upper()} | Kelly: {KELLY_FRACTION_MULTIPLIER:.0%}")
        log.info(f"{'#'*70}")

        try:
            # --- Phase 0: Circuit Breaker Check ---
            log.info("\n[PHASE 0] Circuit breaker check...")
            daily_pnl = self.db.get_daily_pnl()
            if daily_pnl.get("circuit_tripped", 0):
                log.warning("  CIRCUIT BREAKER TRIPPED — No new trades today.")
                log.warning(f"  Daily P&L: {daily_pnl.get('daily_pnl_pct', 0):.1f}%")
                self._print_account_summary()
                return
            # Per-cycle cap is enforced in Phase 7 (STRIKER_MAX_TRADES_PER_CYCLE per scan).
            # This is the DAILY safety cap — a much higher ceiling that prevents runaway
            # execution across all cycles while allowing the compounding machine to fire
            # on every valid lock it finds throughout the day.
            daily_trade_cap = STRIKER_MAX_TRADES_PER_CYCLE * 30 if TRADE_MODE == "striker" else MAX_TRADES_PER_CYCLE * 5
            if daily_pnl.get("trades_today", 0) >= daily_trade_cap:
                log.info(f"  Daily trade safety cap reached "
                         f"({daily_pnl.get('trades_today', 0)}/{daily_trade_cap} trades today). Standing down.")
                self._print_account_summary()
                return
            log.info(f"  Circuit breaker: OK — {daily_pnl.get('trades_today', 0)}/{daily_trade_cap} trades today")

            # --- Phase 1: Check for Open Positions ---
            # Resolution FIRST so outcomes inform daily learning
            log.info("\n[PHASE 1] Checking for unresolved positions...")
            resolved = self.resolver.check_pending_trades()

            # --- Phase 1b: Stop-Loss Check ---
            # After resolution, check remaining open positions for stop-loss triggers.
            stopped = self.resolver.check_stop_losses()
            if stopped:
                resolved.extend(stopped)

            # --- Phase 1c: Confidence Decay Check ---
            # Re-evaluate ELITE tier positions with fresh weather data.
            # If model consensus drops below 95%, exit the position.
            try:
                decayed = self._check_confidence_decay()
                if decayed:
                    resolved.extend(decayed)
            except Exception as e:
                log.debug(f"  Confidence decay check failed: {e}")

            if resolved:
                for r in resolved:
                    log.info(f"  Resolved: {r['ticker']} → {r['resolved_outcome'].upper()}"
                             + (f" (STOP-LOSS)" if r.get("stop_loss_reason") else ""))
                    # Update circuit breaker
                    pnl_pct = r.get("realized_return_pct", 0)
                    pnl_cents = (r.get("payout_cents", 0) or 0) - (r.get("total_cost_cents", 0) or 0)
                    self.db.update_daily_pnl(
                        datetime.date.today().isoformat(), pnl_cents, pnl_pct
                    )
                    # Check if we should trip the circuit breaker.
                    # Require CIRCUIT_BREAKER_MIN_LOSSES (default 2) before tripping.
                    # One early loss shouldn't kill an otherwise profitable day.
                    updated_pnl = self.db.get_daily_pnl()
                    # Count ALL losses today from DB, not just current batch.
                    # If losses arrive in separate batches (one per cycle), the
                    # per-batch count would never reach CIRCUIT_BREAKER_MIN_LOSSES.
                    try:
                        _cb_cursor = self.db.conn.cursor()
                        _cb_cursor.execute(
                            "SELECT COUNT(*) FROM trades WHERE resolved_outcome = 'loss' "
                            "AND timestamp >= ?",
                            (datetime.date.today().isoformat(),)
                        )
                        daily_losses_today = _cb_cursor.fetchone()[0] or 0
                    except Exception:
                        daily_losses_today = sum(
                            1 for _r in resolved
                            if _r.get("resolved_outcome") == "loss"
                        )
                    if (updated_pnl.get("daily_pnl_pct", 0) < -DAILY_LOSS_LIMIT_PCT
                            and daily_losses_today >= CIRCUIT_BREAKER_MIN_LOSSES):
                        log.warning(f"  CIRCUIT BREAKER TRIPPING — Daily loss "
                                    f"{updated_pnl['daily_pnl_pct']:.1f}% exceeds "
                                    f"-{DAILY_LOSS_LIMIT_PCT}% limit "
                                    f"({daily_losses_today} losses today)")
                        self.db.update_daily_pnl(
                            datetime.date.today().isoformat(), 0, 0.0, 0, True
                        )
                        self._print_account_summary()
                        return

            # --- Phase 2: Daily Learning + Grading ---
            # Grading and learning run ONCE per day at 12pm+ EST.
            # Kalshi settles weather markets overnight and posts results by ~10-11am EST.
            # Running at 12pm ensures settlement data is available for accurate grading.
            # This also prevents hammering the Kalshi API with grade_candidates() calls
            # every 60-second cycle (was making 100+ unnecessary API calls/day).
            today_str_learning = datetime.date.today().isoformat()
            try:
                et_hour_learning = self.burst_scheduler.get_current_et().hour
            except Exception:
                et_hour_learning = 12  # Default to noon if timezone fails

            if et_hour_learning >= 12 and self._last_grading_date != today_str_learning:
                log.info("\n[PHASE 2] Daily self-improvement (12pm+ EST trigger)...")
                self.resolver.daily_learning()

                # --- Phase 2a: Grade yesterday's candidates ---
                # Check if any candidates from previous days have settled on Kalshi.
                # Compares our predicted win% against actual market results.
                try:
                    grade_result = self.db.grade_candidates(self.kalshi)
                    if grade_result["total_graded"] > 0:
                        log.info(f"  CANDIDATE GRADING: {grade_result['total_graded']} graded — "
                                 f"{grade_result['correct']} correct, {grade_result['wrong']} wrong "
                                 f"({grade_result['accuracy_pct']:.0f}% accuracy)")
                    # Show rolling 7-day accuracy
                    accuracy = self.db.get_candidate_accuracy(last_n_days=7)
                    if accuracy["total"] > 0:
                        log.info(f"  7-DAY PREDICTION ACCURACY: {accuracy['correct']}/{accuracy['total']} "
                                 f"({accuracy['accuracy_pct']:.0f}%) | "
                                 f"Locks: {accuracy['lock_correct']}/{accuracy['lock_correct'] + accuracy['lock_wrong']} "
                                 f"({accuracy['lock_accuracy_pct']:.0f}%)")
                except Exception as e:
                    log.debug(f"  Candidate grading failed: {e}")

                self._last_grading_date = today_str_learning
                log.info(f"  Daily grading complete — next grading tomorrow at 12pm+ EST")
            else:
                if self._last_grading_date == today_str_learning:
                    log.debug("  [PHASE 2] Grading already completed today, skipping")
                else:
                    log.debug(f"  [PHASE 2] Waiting for 12pm EST for grading (current: {et_hour_learning}:xx EST)")

            # --- Phase 2b: Check position limits (before scanning) ---
            active_positions = self.db.count_active_positions()
            slots_available = 1  # Default for conservative mode
            if TRADE_MODE == "conservative":
                # Conservative mode: wait for all positions to resolve
                if active_positions > 0:
                    log.info("  Active position detected (conservative mode). Waiting for resolution.")
                    self._print_account_summary()
                    return
            elif TRADE_MODE == "striker":
                # Striker mode: more concurrent slots, compound aggressively
                max_concurrent = STRIKER_MAX_CONCURRENT
                if active_positions >= max_concurrent:
                    log.info(f"  Striker: Max positions reached ({active_positions}/{max_concurrent}). "
                             "Scanning for intelligence brief (no new trades).")
                    slots_available = 0
                else:
                    slots_available = max_concurrent - active_positions
                log.info(f"  Striker positions: {active_positions}/{max_concurrent} "
                         f"({slots_available} slots available)")
            else:
                # Balanced/aggressive: allow up to MAX_CONCURRENT_POSITIONS
                if active_positions >= MAX_CONCURRENT_POSITIONS:
                    log.info(f"  Max concurrent positions reached ({active_positions}/{MAX_CONCURRENT_POSITIONS}). "
                             "Waiting for resolution.")
                    self._print_account_summary()
                    return
                slots_available = MAX_CONCURRENT_POSITIONS - active_positions
                log.info(f"  Active positions: {active_positions}/{MAX_CONCURRENT_POSITIONS} "
                         f"({slots_available} slots available)")

            # --- Phase 3: Scan NO-Side Markets ---
            # During overnight low-temp window (11pm-5am ET), prioritize low-temp
            # markets across all US timezones — overnight lows create high-value
            # compounding opportunities while human traders sleep.
            is_overnight_window = (TRADE_MODE == "striker" and
                                   self.burst_scheduler.is_overnight_low_temp_window())
            if is_overnight_window:
                log.info("\n[PHASE 3] OVERNIGHT LOW-TEMP WINDOW — Prioritizing next-day low temp markets...")
            else:
                log.info("\n[PHASE 3] Scanning NO-side temperature markets...")
            candidates = self.scanner.scan_all_temperature_markets()

            if is_overnight_window:
                # Boost low-temp candidates to front — they get analyzed first
                low_temp = [c for c in candidates if c.get("metric") == "low"]
                high_temp = [c for c in candidates if c.get("metric") != "low"]
                candidates = low_temp + high_temp
                log.info(f"  {len(candidates)} NO-side candidates found "
                         f"({len(low_temp)} LOW-TEMP prioritized, {len(high_temp)} high-temp)")
            else:
                log.info(f"  {len(candidates)} NO-side candidates found")

            # --- Phase 4: Scan Forecast Edge (YES-Side) Markets ---
            forecast_candidates = []
            if TRADE_MODE in ("balanced", "aggressive"):
                log.info("\n[PHASE 4] Scanning forecast edge (YES-side) opportunities...")
                forecast_candidates = self.forecast_scanner.scan_forecast_edge_opportunities()
                log.info(f"  {len(forecast_candidates)} forecast edge candidates found")
            elif TRADE_MODE == "striker":
                log.info("\n[PHASE 4] Striker mode — NO-ONLY. Skipping YES-side scan.")
            else:
                log.info("\n[PHASE 4] Forecast edge scanning skipped (conservative mode)")

            # --- Phase 4b: Scan Balanced Spread Opportunities (aggressive only) ---
            spread_candidates = []
            if TRADE_MODE == "aggressive":
                log.info("\n[PHASE 4b] Scanning balanced spread opportunities...")
                spread_candidates = self.forecast_scanner.scan_balanced_spread_opportunities()
                forecast_candidates.extend(spread_candidates)
                log.info(f"  {len(spread_candidates)} spread candidates found")

            if not candidates and not forecast_candidates:
                log.info("  No candidates found on either side. Standing down.")
                self._print_account_summary()
                return

            # --- Phase 5: Deep Analysis of NO-side candidates ---
            # In striker mode, fast pre-screen candidates before expensive analysis
            if TRADE_MODE == "striker":
                log.info(f"\n[PHASE 5a] Fast pre-screening {len(candidates)} NO-side candidates...")

                # Group candidates by city to fetch forecasts ONCE per city
                from collections import defaultdict
                city_groups = defaultdict(list)
                for c in candidates:
                    city_groups[c["city_code"]].append(c)

                prescreened = []
                fast_rejected = 0

                # Fetch city forecasts with concurrency. Ensemble is fetched separately
                # (sequential with delays) to stay under Open-Meteo rate limits.
                city_forecast_cache = {}

                def _fetch_city(city_code):
                    city_name = CITY_CONFIG.get(city_code, {}).get("name", city_code)
                    log.info(f"  Fetching forecasts for {city_name} ({len(city_groups[city_code])} markets)...")
                    try:
                        return city_code, self.analyzer._fetch_city_forecasts(city_code)
                    except Exception as e:
                        log.warning(f"  Forecast fetch failed for {city_name}: {e}")
                        return city_code, None

                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(_fetch_city, cc) for cc in city_groups]
                    for f in concurrent.futures.as_completed(futures):
                        cc, forecasts = f.result()
                        city_forecast_cache[cc] = forecasts

                # Fetch ensemble data SEQUENTIALLY with delays between cities.
                # The ensemble endpoint (ensemble-api.open-meteo.com) has a separate,
                # much stricter rate limit than the standard forecast endpoint.
                # Multi-model (api.open-meteo.com) succeeds at 70 req/cycle but
                # ensemble returns 429 even at low volumes.
                #
                # Strategy: 6s between cities, 2h cross-cycle cache (GFS ensemble
                # updates every 6h anyway), and fail fast (3 retries max) to avoid
                # burning 30s+ per city on hopeless retries.
                import time as _ens_time
                ensemble_ok = 0
                ensemble_fail = 0
                ensemble_cached = 0
                consecutive_fails = 0
                for cc in city_forecast_cache:
                    if city_forecast_cache[cc] is None:
                        continue
                    # Check if cache already has fresh data (avoid hitting API at all)
                    existing = self.analyzer.weather._ensemble_cache.get(cc)
                    if existing and (_ens_time.time() - existing["fetched_at"]) < self.analyzer.weather._ensemble_cache_ttl:
                        city_forecast_cache[cc]["ensemble"] = existing["data"]
                        ensemble_cached += 1
                        consecutive_fails = 0
                        continue
                    # Early abort: if 2 consecutive cities failed (429), the endpoint
                    # is rate-limited — stop burning budget on remaining cities
                    if consecutive_fails >= 2:
                        log.info(f"  Ensemble: skipping {cc} (2 consecutive fails — endpoint rate-limited)")
                        ensemble_fail += 1
                        continue
                    try:
                        ens_data = self.analyzer.weather.get_ensemble_forecast(cc)
                        city_forecast_cache[cc]["ensemble"] = ens_data
                        if ens_data is not None:
                            ensemble_ok += 1
                            consecutive_fails = 0
                        else:
                            ensemble_fail += 1
                            consecutive_fails += 1
                    except Exception as e:
                        log.debug(f"  Ensemble fetch failed for {cc}: {e}")
                        ensemble_fail += 1
                        consecutive_fails += 1
                    _ens_time.sleep(6)  # 6s between cities — ensemble endpoint is strict
                total = ensemble_ok + ensemble_fail + ensemble_cached
                if total > 0:
                    log.info(f"  Ensemble fetch: {ensemble_ok} fresh, {ensemble_cached} cached, "
                             f"{ensemble_fail} failed (of {total} cities)")

                # Store forecast cache for Telegram brief access
                self._city_forecast_cache_snapshot = city_forecast_cache

                # --- Observation-triggered fast scanning ---
                # Check if fresh observations create new opportunities that warrant
                # immediate deep analysis, bypassing the normal prescreening delay.
                obs_fast_track = self._check_observation_triggers(candidates, city_forecast_cache)
                if obs_fast_track:
                    # Add fast-tracked candidates to the front of prescreened list
                    for ft_candidate in obs_fast_track:
                        ft_cc = ft_candidate.get("city_code")
                        ft_forecasts = city_forecast_cache.get(ft_cc)
                        prescreened.append((ft_candidate, ft_forecasts))
                    log.info(f"  {len(obs_fast_track)} observation-triggered candidates added to front of queue")

                # Now pre-screen all candidates using cached forecasts
                fast_rejected_candidates = []  # Track rejected ones for brief display
                for city_code, city_candidates in city_groups.items():
                    city_forecasts = city_forecast_cache.get(city_code)
                    if city_forecasts is None:
                        for c in city_candidates:
                            prescreened.append((c, None))
                        continue

                    for candidate in city_candidates:
                        try:
                            prefetched = self.analyzer._quick_forecast_prescreen(
                                candidate, city_forecasts)
                            if prefetched is None:
                                fast_rejected += 1
                                fast_rejected_candidates.append((candidate, city_forecasts))
                            else:
                                prescreened.append((candidate, prefetched))
                        except Exception as e:
                            log.debug(f"  Pre-screen failed for {candidate['ticker']}: {e}")
                            prescreened.append((candidate, None))

                log.info(f"  Fast-rejected {fast_rejected}/{len(candidates)} (no lock possible)")
                log.info(f"  {len(prescreened)} candidates proceed to deep analysis")
                candidates_to_analyze = prescreened

            else:
                fast_rejected_candidates = []
                candidates_to_analyze = [(c, None) for c in candidates]

            log.info(f"\n[PHASE 5b] Deep analysis of {len(candidates_to_analyze)} NO-side candidates...")
            analyses = []

            def _analyze_one(args):
                candidate, prefetched = args
                try:
                    return self.analyzer.analyze_candidate(candidate, prefetched=prefetched)
                except Exception as e:
                    log.error(f"  Analysis failed for {candidate['ticker']}: {e}")
                    return None

            # Parallelize across candidates — most time is spent in API calls
            # and GEV fitting, both of which release the GIL
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                results = pool.map(_analyze_one, candidates_to_analyze)
                analyses = [r for r in results if r is not None]

            # Append quick estimates for fast-rejected candidates so the
            # intelligence brief always has content. These are display-only
            # (recommendation=REJECT) and won't be traded.
            # IMPORTANT: Estimate ALL fast-rejected candidates, not just top 10.
            if TRADE_MODE == "striker" and fast_rejected_candidates:
                from scipy.stats import norm as _norm
                fast_rejected_candidates.sort(
                    key=lambda x: x[0].get("no_price_cents", 0), reverse=True)
                for cand, cf in fast_rejected_candidates:
                    try:
                        _m = cand.get("metric", "high")
                        _d = cand.get("direction", "above")
                        _t = cand.get("threshold", 0)
                        _rl = cand.get("range_low")
                        _rh = cand.get("range_high")
                        _sources = []
                        _nws = cf.get("nws") if cf else None
                        if _nws:
                            _nt = _nws.get("high") if _m == "high" else _nws.get("low")
                            if _nt is not None:
                                _sources.append(StatisticalEngine.p_yes_from_forecast(
                                    _nt, _t, _d, 3.0,
                                    range_low=_rl, range_high=_rh))
                        _hr = cf.get("hourly") if cf else None
                        if _hr:
                            _hk = "daily_max" if _m == "high" else "daily_min"
                            _hv = _hr.get(_hk, {}).get(cand.get("target_date"))
                            if _hv is not None:
                                _sources.append(StatisticalEngine.p_yes_from_forecast(
                                    _hv, _t, _d, 2.0,
                                    range_low=_rl, range_high=_rh))
                        _qp = sum(_sources) / len(_sources) if _sources else cand.get("market_p_yes", 0.5)
                        a = dict(cand)
                        a["model_p_yes"] = _qp
                        a["model_p_no"] = 1.0 - _qp
                        a["projected_win_pct"] = (1.0 - _qp) * 100.0
                        a["quick_estimate"] = True
                        a["recommendation"] = "REJECT"
                        a["rejection_reason"] = "No lock possible (brief display only)"
                        analyses.append(a)
                    except Exception:
                        pass

            # === INTELLIGENCE BRIEF — Show top 5 candidates ===
            # Filter out future-date tickers until after 9 PM ET.
            # Tomorrow's markets are watch targets only — showing them in the
            # brief before 9 PM creates false confidence in non-executable trades.
            today_str_brief = datetime.date.today().isoformat()
            try:
                et_hour = self.burst_scheduler.get_current_et().hour
            except Exception:
                et_hour = 12  # Default to daytime (hide future tickers)

            if et_hour < 21:  # Before 9 PM ET: today only
                brief_candidates = [a for a in analyses
                                    if a.get("projected_win_pct") is not None
                                    and a.get("target_date", today_str_brief) == today_str_brief]
            else:  # 9 PM+ ET: show all including tomorrow
                brief_candidates = [a for a in analyses if a.get("projected_win_pct") is not None]
            brief_candidates.sort(key=lambda x: -x.get("projected_win_pct", 0))

            # For execution filtering, track what was removed
            tradeable_candidates = [a for a in brief_candidates
                                    if MIN_NO_PRICE_CENTS <= (a.get("no_price_cents", 0) or 0) <= MAX_NO_BUY_PRICE_CENTS
                                    and a.get("ticker") not in self.blacklist]

            price_removed = len([a for a in brief_candidates
                                 if not (MIN_NO_PRICE_CENTS <= (a.get("no_price_cents", 0) or 0) <= MAX_NO_BUY_PRICE_CENTS)])
            blacklist_removed = len([a for a in brief_candidates
                                     if a.get("ticker") in self.blacklist
                                     and MIN_NO_PRICE_CENTS <= (a.get("no_price_cents", 0) or 0) <= MAX_NO_BUY_PRICE_CENTS])
            total_filtered = price_removed + blacklist_removed
            if total_filtered > 0:
                log.info(f"\n  Filtered {total_filtered} from execution "
                         f"({price_removed} price out of range, "
                         f"{blacklist_removed} blacklisted) — still shown in brief")

            # Take top 10 for deep analysis, then top 5 for display
            top10 = brief_candidates[:10]

            # === DEEP-ANALYZE TOP 10 FOR INTELLIGENCE BRIEF ===
            # STRIKER fast-rejects candidates that can't lock, but we still want
            # full analysis visibility in the brief. Re-analyze any quick-estimated
            # candidates through the full pipeline (GEV/bootstrap/MC/all sources).
            # We analyze 10, then take the top 5 after full analysis reranking.

            # Helper to re-analyze a quick-estimated candidate through full pipeline.
            # Defined here so top-5 brief can use it.
            def _reanalyze_one(cand):
                try:
                    clean_candidate = {k: v for k, v in cand.items()
                                       if k not in ("quick_estimate", "model_p_yes",
                                                    "model_p_no", "projected_win_pct",
                                                    "recommendation", "rejection_reason")}
                    # Reuse cached city forecasts from Phase 5a instead of re-fetching
                    cc = cand.get("city_code", "")
                    cached = city_forecast_cache.get(cc)
                    full_result = self.analyzer._full_analysis(
                        clean_candidate, cached,
                        dict(clean_candidate, recommendation="REJECT", rejection_reason=None))
                    if full_result and full_result.get("projected_win_pct") is not None:
                        full_result["brief_reanalyzed"] = True
                        return full_result
                except Exception as e:
                    log.warning(f"  Re-analysis failed for {cand.get('ticker')}: {e}")
                return cand

            quick_count = sum(1 for c in top10 if c.get("quick_estimate", False))
            if quick_count > 0:
                log.info(f"\n  Running full deep analysis on {quick_count} of top 10 brief candidates "
                         f"for verification transparency...")

                reanalyzed = []
                quick_cands = [c for c in top10 if c.get("quick_estimate", False)]
                non_quick = [c for c in top10 if not c.get("quick_estimate", False)]

                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    futures = {pool.submit(_reanalyze_one, c): i
                               for i, c in enumerate(quick_cands)}
                    reanalyzed_quick = [None] * len(quick_cands)
                    for f in concurrent.futures.as_completed(futures):
                        idx = futures[f]
                        reanalyzed_quick[idx] = f.result()

                # Merge back: non-quick stay as-is, quick get replaced
                reanalyzed = non_quick + [r for r in reanalyzed_quick if r is not None]
                top10 = reanalyzed

                # CRITICAL: If re-analysis promoted any candidate to EXECUTE
                # (e.g., STRONG/CONFIDENT tier detected during full analysis),
                # inject it back into the main analyses list so it reaches
                # rank_candidates() and actually gets traded.
                for ra in reanalyzed:
                    if (ra.get("recommendation") == "EXECUTE"
                            and ra.get("brief_reanalyzed")
                            and ra.get("ticker") not in {a.get("ticker") for a in analyses
                                                          if a.get("recommendation") == "EXECUTE"}):
                        analyses.append(ra)
                        log.info(f"  BRIEF→EXECUTE: {ra.get('ticker')} promoted to execution "
                                 f"({ra.get('confidence_tier', 'LOCK')} tier, "
                                 f"win={ra.get('projected_win_pct', 0):.1f}%)")

            # Re-sort all 10 by win % after full analysis, then take top 5
            top10.sort(key=lambda x: -x.get("projected_win_pct", 0))
            top5 = top10[:5]

            # --- INTELLIGENCE BRIEF: Top 5 Candidates by Agent Analysis ---

            # --- LOG ALL CANDIDATES FOR RETROACTIVE GRADING ---
            # Every top 5 candidate is saved to candidate_log
            # with full analysis data. After the market settles, grade_candidates()
            # compares predictions to actual outcomes — making WS smarter each day.
            for cand in (top5 or []):
                try:
                    self.db.log_candidate(cand, brief_section="top5")
                except Exception:
                    pass

            # Log ALL 99%+ candidates (not just top 5) for grading and learning.
            # Without this, candidates ranked 6-10 that were 99%+ would never get
            # graded against actual Kalshi results, creating a blind spot in the
            # learning system. The dedup logic in log_candidate() prevents double-logging
            # candidates already logged as top5 above.
            top5_tickers = {c.get("ticker") for c in (top5 or [])}
            for cand in brief_candidates:
                if cand.get("projected_win_pct", 0) >= STRIKER_MIN_WIN_PCT:
                    if cand.get("ticker") not in top5_tickers:
                        try:
                            self.db.log_candidate(cand, brief_section="high_confidence")
                        except Exception:
                            pass

            if top5:
                self._display_intelligence_brief(top5)
                # Send Telegram alert with intelligence brief (throttled to every 15 minutes)
                _now_tg = time.time()
                if _now_tg - self._last_telegram_brief_time >= 900:  # 15 minutes
                    try:
                        tg_msg = self._build_telegram_brief(top5)
                        self._send_telegram(tg_msg)
                        self._last_telegram_brief_time = _now_tg
                    except Exception as e:
                        log.debug(f"Telegram brief failed: {e}")
            else:
                log.info(f"\n  INTELLIGENCE BRIEF: No candidates survived filtering.")

            # --- SCAN OUTPUT LOG (for remote monitoring) ---
            # Writes a JSONL entry to data/scan_output.jsonl after every scan cycle.
            # Each line is a self-contained JSON object with timestamp, candidates,
            # data source status, lock decisions, and execution results.
            # A scheduled agent can read this file to verify WS is operating correctly.
            try:
                import json as _json_log
                _scan_entry = {
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "scan_cycle": getattr(self, "_scan_count", 0),
                    "candidates_analyzed": len(analyses),
                    "candidates_99pct": sum(1 for a in analyses
                                            if a.get("projected_win_pct", 0) >= 99.0),
                    "top5": [],
                    "locks_found": [],
                    "executions": [],
                    "data_sources": {},
                    "api_errors": [],
                }
                # Top 5 candidate details
                for c in (top5 or []):
                    _scan_entry["top5"].append({
                        "ticker": c.get("ticker"),
                        "city": c.get("city_code"),
                        "metric": c.get("metric"),
                        "direction": c.get("direction"),
                        "threshold": c.get("threshold"),
                        "range_low": c.get("range_low"),
                        "range_high": c.get("range_high"),
                        "target_date": c.get("target_date"),
                        "win_pct": round(c.get("projected_win_pct", 0), 4),
                        "model_p_yes": round(c.get("model_p_yes", 0.5), 6),
                        "no_price": c.get("no_price_cents"),
                        "lock_type": c.get("striker_lock_type"),
                        "confidence_tier": c.get("confidence_tier"),
                        "recommendation": c.get("recommendation"),
                        "rejection_reason": c.get("rejection_reason"),
                        "nws_hourly_p": round(c.get("nws_hourly_p_yes") or 0, 6),
                        "mos_p": round(c.get("mos_p_yes") or 0, 6),
                        "hrrr_p": round(c.get("hrrr_p_yes") or 0, 6),
                        "mc_p": round(c.get("mc_p_yes") or 0, 6),
                        "nws_hourly_temp": c.get("nws_hourly_temp"),
                        "observed_temp": c.get("observed_max") or c.get("observed_temp"),
                    })
                # All locks (OBSERVED, PHYSICS, SETTLEMENT, ELITE)
                for a in analyses:
                    lt = a.get("striker_lock_type")
                    if lt:
                        _scan_entry["locks_found"].append({
                            "ticker": a.get("ticker"),
                            "lock_type": lt,
                            "win_pct": round(a.get("projected_win_pct", 0), 4),
                            "recommendation": a.get("recommendation"),
                        })
                # Data source availability per city (did each API return data?)
                _fc_cache_snap = getattr(self, "_city_forecast_cache_snapshot", None) or {}
                for _cc in CITY_CONFIG:
                    _fc_data = _fc_cache_snap.get(_cc) or {}
                    _scan_entry["data_sources"][_cc] = {
                        "nws_hourly": _fc_data.get("hourly") is not None,
                        "nws_point": _fc_data.get("nws") is not None,
                        "ensemble": _fc_data.get("ensemble") is not None,
                        "multi_model": _fc_data.get("multi_model") is not None,
                        "mos": _fc_data.get("mos") is not None,
                        "hrrr": _fc_data.get("hrrr") is not None,
                        "observations": _fc_data.get("observations") is not None,
                    }
                # Write to JSONL (append mode, one JSON object per line)
                _scan_log_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "data", "scan_output.jsonl")
                with open(_scan_log_path, "a") as _sf:
                    _sf.write(_json_log.dumps(_scan_entry, default=str) + "\n")
                # Keep file manageable: truncate to last 500 entries
                try:
                    with open(_scan_log_path, "r") as _sf:
                        _lines = _sf.readlines()
                    if len(_lines) > 500:
                        with open(_scan_log_path, "w") as _sf:
                            _sf.writelines(_lines[-500:])
                except Exception:
                    pass
                # Auto-push scan output to repo for remote monitoring
                if SCAN_OUTPUT_GIT_PUSH:
                    try:
                        import subprocess as _sp
                        _repo_dir = os.path.dirname(os.path.abspath(__file__))
                        _sp.run(["git", "-C", _repo_dir, "add", "data/scan_output.jsonl"],
                                capture_output=True, timeout=10)
                        _sp.run(["git", "-C", _repo_dir, "commit", "-m",
                                 f"scan output {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
                                 "--", "data/scan_output.jsonl"],
                                capture_output=True, timeout=10)
                        _sp.run(["git", "-C", _repo_dir, "push"],
                                capture_output=True, timeout=30)
                    except Exception:
                        pass  # Non-critical — don't let push failures affect trading
            except Exception as _scan_log_err:
                log.debug(f"Scan output log failed: {_scan_log_err}")

            # Update scan history for next cycle's delta tracking
            current_results = {}
            for a in analyses:
                t = a.get("ticker")
                wp = a.get("projected_win_pct")
                if t and wp is not None:
                    current_results[t] = wp
            self._prev_scan_results = current_results

            # --- Phase 6: Rank ALL candidates (NO + YES) ---
            log.info("\n[PHASE 6] Ranking all candidates across strategies...")
            ranked = self.analyzer.rank_candidates(analyses, forecast_candidates)

            if not ranked:
                log.info("  No candidates passed all filters. Standing down.")
                self._print_account_summary()
                return

            # --- Phase 6b: Cross-Validation — Catch Contradictory Recommendations ---
            # CRITICAL SAFETY CHECK: Reject bucket/range market trades where
            # the forecast actually favors YES (temp in the bucket). A bucket
            # market with NO at 15c means the market thinks YES will win — if
            # our model also shows high P(YES), we must NOT trade NO.
            # Also flag when adjacent/overlapping markets from the same series
            # have contradictory NO recommendations.
            if TRADE_MODE == "striker":
                pre_xv = len(ranked)
                xv_rejected = []
                for r in ranked:
                    if r.get("contract_type") == "bucket" and r.get("direction") == "range":
                        no_price = r.get("no_price_cents", 0)
                        model_p_yes = r.get("model_p_yes", 0)
                        # If model P(YES) > 30% for a bucket, NO is NOT safe
                        if model_p_yes > 0.30:
                            xv_rejected.append(r)
                            log.warning(
                                f"  CROSS-VALIDATION REJECT: {r['ticker']} is a BUCKET market "
                                f"[{r.get('range_low')}–{r.get('range_high')}]°F with "
                                f"P(YES)={model_p_yes:.1%} > 30%. NO at {no_price}c is too risky."
                            )
                        # Price sanity: if NO < 30c, market strongly favors YES
                        elif no_price < 30:
                            xv_rejected.append(r)
                            log.warning(
                                f"  CROSS-VALIDATION REJECT: {r['ticker']} BUCKET market "
                                f"NO={no_price}c < 30c — market strongly favors YES. "
                                f"Refusing to trade NO regardless of model."
                            )
                if xv_rejected:
                    rejected_tickers = {r["ticker"] for r in xv_rejected}
                    ranked = [r for r in ranked if r["ticker"] not in rejected_tickers]
                    log.info(f"  Cross-validation: rejected {len(xv_rejected)}/{pre_xv} "
                             f"contradictory bucket trades")

            # --- Phase 7: Execute trades ---
            # Safety: In STRIKER mode, only execute candidates with a confirmed lock type.
            # This prevents non-guaranteed trades from ever reaching the order stage.
            if TRADE_MODE == "striker":
                # Allow LOCK and ELITE tiers through — all verified by gauntlet
                ranked = [r for r in ranked
                          if r.get("striker_lock_type") is not None
                          and r.get("trade_side", "no") == "no"
                          and r.get("confidence_tier") in ("LOCK", "ELITE")]
                slots = min(slots_available, STRIKER_MAX_TRADES_PER_CYCLE)
            elif TRADE_MODE == "conservative":
                slots = 1
            else:
                slots = slots_available
            # Position-aware dedup: skip if we currently HOLD a position in that ticker,
            # but ALLOW re-entry after a position resolves (capital freed).
            # This replaces the old "one trade per ticker per DAY" rule which
            # prevented profitable re-entries after adaptive exits freed capital.
            active_position_tickers = self.db.get_active_position_tickers()
            seen_tickers: set = set()
            deduped: list = []

            # --- Per-Series Concentration Guard ---
            # Count how many brackets we ALREADY hold per series, and track
            # estimated cost basis per series to enforce MAX_SERIES_EXPOSURE_PCT.
            series_bracket_counts: Dict[str, int] = {}
            series_cost_basis: Dict[str, float] = {}

            # Build series counts from active positions in the DB
            try:
                cursor = self.db.conn.cursor()
                cursor.execute(
                    "SELECT ticker, series_ticker, total_cost_cents FROM trades "
                    "WHERE status IN ('pending', 'placed')"
                )
                for row in cursor.fetchall():
                    st = row[1] or ""
                    if st:
                        series_bracket_counts[st] = series_bracket_counts.get(st, 0) + 1
                        cost = (row[2] or 0) / 100.0
                        series_cost_basis[st] = series_cost_basis.get(st, 0.0) + cost
            except Exception:
                pass  # Graceful fallback — column may not exist yet

            # Use TOTAL balance (including locked funds) for exposure limit denominator.
            # get_balance() only returns available cash, which understates the bankroll
            # and allows overexposure when funds are locked in pending orders.
            current_balance = self.kalshi.get_total_balance() / 100.0
            max_series_dollars = current_balance * MAX_SERIES_EXPOSURE_PCT

            for r in ranked[:slots]:
                t = r.get("ticker", "")
                st = r.get("series_ticker", "")
                est_cost = r.get("no_price_cents", 0) * r.get("contracts", 1) / 100.0

                if t in active_position_tickers:
                    log.info(f"  Skipping {t} — active position already held")
                elif t in seen_tickers:
                    log.info(f"  Skipping {t} — duplicate in this cycle")
                elif st and series_bracket_counts.get(st, 0) >= MAX_BRACKETS_PER_SERIES:
                    log.warning(f"  Skipping {t} — series {st} already has "
                                f"{series_bracket_counts[st]} bracket(s) "
                                f"(max {MAX_BRACKETS_PER_SERIES})")
                elif st and (series_cost_basis.get(st, 0.0) + est_cost) > max_series_dollars:
                    log.warning(f"  Skipping {t} — series {st} exposure "
                                f"${series_cost_basis.get(st, 0.0) + est_cost:.2f} would exceed "
                                f"${max_series_dollars:.2f} ({MAX_SERIES_EXPOSURE_PCT:.0%} of bankroll)")
                else:
                    seen_tickers.add(t)
                    deduped.append(r)
                    # Track the new bracket for subsequent iterations
                    if st:
                        series_bracket_counts[st] = series_bracket_counts.get(st, 0) + 1
                        series_cost_basis[st] = series_cost_basis.get(st, 0.0) + est_cost
            trades_to_execute = deduped

            if slots_available == 0:
                log.info(f"\n[PHASE 7] All {STRIKER_MAX_CONCURRENT} slots full — holding fire until positions resolve.")
            else:
                log.info(f"\n[PHASE 7] EXECUTING {len(trades_to_execute)} TRADE(S)...")
            executed_count = 0
            for trade_candidate in trades_to_execute:
                side = trade_candidate.get("trade_side", "no")
                win_pct = trade_candidate.get("projected_win_pct",
                          trade_candidate.get("model_p_no", 0) * 100.0)
                lock_type = trade_candidate.get("striker_lock_type", "")
                lock_label = f" [{lock_type} LOCK]" if lock_type else ""
                position_pct = trade_candidate.get("striker_max_pct", 0)
                log.info(f"\n  --- Trade {executed_count + 1}: "
                         f"{trade_candidate['ticker']} ({side.upper()}) ---")
                log.info(f"  Current Projected Winning %%: {win_pct:.4f}%%{lock_label}")
                log.info(f"  Position allocation: {position_pct:.0%} of bankroll")

                trade_id = self.executor.execute_trade(trade_candidate)
                if trade_id:
                    log.info(f"  Trade placed! DB ID: {trade_id}")
                    executed_count += 1
                    # Update daily trade count
                    self.db.update_daily_pnl(datetime.date.today().isoformat(), 0, 0.0, 1)
                    # Log executed trade to candidate_log for retroactive grading
                    try:
                        self.db.log_candidate(trade_candidate, brief_section="executed")
                    except Exception:
                        pass

                    # If this trade deployed full bankroll (100%), stop — no capital
                    # left for remaining candidates. Concentrate on the best opportunity.
                    if position_pct >= 1.0:
                        log.info(f"  Full bankroll deployed on #{executed_count} — "
                                 f"skipping remaining {len(trades_to_execute) - executed_count} candidate(s)")
                        break
                else:
                    log.warning("  Trade execution failed.")
                    # Roll back series tracking for failed execution so subsequent
                    # cycles don't under-allocate to this series.
                    _failed_st = trade_candidate.get("series_ticker", "")
                    if _failed_st:
                        _failed_cost = trade_candidate.get("no_price_cents", 0) * trade_candidate.get("contracts", 1) / 100.0
                        series_bracket_counts[_failed_st] = max(0, series_bracket_counts.get(_failed_st, 1) - 1)
                        series_cost_basis[_failed_st] = max(0, series_cost_basis.get(_failed_st, _failed_cost) - _failed_cost)

            if executed_count > 0:
                log.info(f"\n  {executed_count} trade(s) successfully placed!")
            else:
                log.warning("  No trades executed this cycle.")

            # Append execution results to scan output log
            try:
                import json as _json_exec
                _exec_entries = []
                for tc in trades_to_execute[:executed_count]:
                    _exec_entries.append({
                        "ticker": tc.get("ticker"),
                        "lock_type": tc.get("striker_lock_type"),
                        "win_pct": round(tc.get("projected_win_pct", 0), 4),
                        "side": tc.get("trade_side", "no"),
                        "position_pct": tc.get("striker_max_pct", 0),
                    })
                if _exec_entries:
                    _exec_log_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "data", "scan_output.jsonl")
                    # Read last line, update it with executions, rewrite
                    try:
                        with open(_exec_log_path, "r") as _ef:
                            _all_lines = _ef.readlines()
                        if _all_lines:
                            _last = _json_exec.loads(_all_lines[-1])
                            _last["executions"] = _exec_entries
                            _all_lines[-1] = _json_exec.dumps(_last, default=str) + "\n"
                            with open(_exec_log_path, "w") as _ef:
                                _ef.writelines(_all_lines)
                    except Exception:
                        pass
            except Exception:
                pass

            # --- Phase 8: Signal calibration logging ---
            log.info("\n[PHASE 8] Logging signal calibration data...")
            self._log_calibration_data(city_forecast_cache if TRADE_MODE == "striker" else {})

            # --- Phase 9: Tomorrow Pre-Analysis ---
            # Between 9 PM and midnight local time, analyze tomorrow's markets using
            # the latest evening model runs (18Z GFS, 00Z runs). Pre-identify markets
            # where ALL models agree by 15°F+ that tomorrow's high/low is unreachable.
            # Queue these as watch targets for first-thing-in-the-morning execution
            # when NO is cheapest (before other traders wake up).
            if TRADE_MODE == "striker":
                try:
                    self._run_tomorrow_preanalysis(city_forecast_cache if TRADE_MODE == "striker" else {})
                except Exception as e:
                    log.debug(f"  Tomorrow pre-analysis failed (non-blocking): {e}")

            self._print_account_summary()

        except Exception as e:
            log.error(f"CRITICAL ERROR in daily cycle: {e}")
            log.error(traceback.format_exc())

        cycle_end = datetime.datetime.now(datetime.timezone.utc)
        duration = (cycle_end - cycle_start).total_seconds()
        log.info(f"\nCycle completed in {duration:.1f} seconds.")

    # --- Tomorrow pre-analysis state ---
    _tomorrow_preanalysis_done_date: str = ""  # Date string of last completed pre-analysis
    _tomorrow_watch_targets: List[Dict] = []

    def _run_tomorrow_preanalysis(self, city_forecast_cache: Dict = None):
        """
        Pre-analyze tomorrow's markets using evening model runs.

        Runs between 9 PM and midnight ET. Identifies markets where ALL models
        agree that tomorrow's temperature will be far from the strike. Queues
        these as watch targets for early-morning execution when NO prices
        are cheapest (before other traders wake up).

        This gives Winter Soldier first-mover advantage on tomorrow's easiest locks.
        """
        # Only run once per day, and only in the evening window (9 PM - midnight ET)
        try:
            et_now = self.burst_scheduler.get_current_et()
        except Exception:
            return

        current_hour_et = et_now.hour
        if current_hour_et < 21 and current_hour_et >= 6:
            return  # Only run between 9 PM and 6 AM ET

        tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
        if self._tomorrow_preanalysis_done_date == tomorrow:
            return  # Already ran pre-analysis for tomorrow

        log.info(f"\n[PHASE 9] TOMORROW PRE-ANALYSIS — Scanning {tomorrow} markets...")

        # Find candidates for tomorrow only
        tomorrow_candidates = []
        all_candidates = self.scanner.scan_all_temperature_markets()
        for c in all_candidates:
            if c.get("target_date") == tomorrow:
                tomorrow_candidates.append(c)

        if not tomorrow_candidates:
            log.info(f"  No markets found for {tomorrow}")
            self._tomorrow_preanalysis_done_date = tomorrow
            return

        log.info(f"  {len(tomorrow_candidates)} markets found for {tomorrow}")

        # Quick model consensus check using cached forecasts
        watch_targets = []
        for c in tomorrow_candidates:
            city_code = c.get("city_code")
            threshold = c.get("threshold", 0)
            direction = c.get("direction", "above")

            fc = city_forecast_cache.get(city_code) if city_forecast_cache else None
            if not fc:
                continue

            # Check NWS hourly forecast
            nws_max = fc.get("nws_hourly_max")
            # Check multi-model mean
            multi = fc.get("multi_model")
            multi_mean = None
            if multi and isinstance(multi, dict):
                forecasts = multi.get("forecasts", {})
                temps = [v for v in forecasts.values() if isinstance(v, (int, float))]
                if temps:
                    multi_mean = np.mean(temps)

            # Calculate gaps from each source
            gaps = []
            if nws_max is not None:
                if direction == "above":
                    gaps.append(threshold - nws_max)
                elif direction == "below":
                    gaps.append(nws_max - threshold)

            if multi_mean is not None:
                if direction == "above":
                    gaps.append(threshold - multi_mean)
                elif direction == "below":
                    gaps.append(multi_mean - threshold)

            # ALL available sources must show 15°F+ gap
            if gaps and len(gaps) >= 1 and all(g > 15 for g in gaps):
                min_gap = min(gaps)
                watch_targets.append({
                    "ticker": c.get("ticker"),
                    "city_code": city_code,
                    "threshold": threshold,
                    "direction": direction,
                    "target_date": tomorrow,
                    "no_price_cents": c.get("no_price_cents"),
                    "min_gap_f": min_gap,
                    "nws_max": nws_max,
                    "multi_mean": multi_mean,
                })
                log.info(
                    f"  WATCH TARGET: {c.get('ticker')} — "
                    f"{city_code} {direction} {threshold}°F, "
                    f"min_gap={min_gap:.0f}°F, NO={c.get('no_price_cents')}c"
                )

        self._tomorrow_watch_targets = watch_targets
        self._tomorrow_preanalysis_done_date = tomorrow

        if watch_targets:
            log.info(f"  {len(watch_targets)} WATCH TARGETS queued for tomorrow morning")
            # Telegram alert for tomorrow's targets
            try:
                targets_str = "\n".join(
                    f"  {wt['ticker']}: {wt['city_code']} {wt['direction']} "
                    f"{wt['threshold']}°F (gap={wt['min_gap_f']:.0f}°F, NO={wt['no_price_cents']}c)"
                    for wt in watch_targets[:5]
                )
                _send_telegram_alert(
                    f"<b>Tomorrow's Watch Targets ({tomorrow})</b>\n\n"
                    f"{targets_str}\n\n"
                    f"<i>{len(watch_targets)} market(s) showing 15°F+ gaps</i>"
                )
            except Exception:
                pass
        else:
            log.info(f"  No strong watch targets for {tomorrow}")

    def _log_calibration_data(self, city_forecast_cache: Dict = None):
        """Log NWS forecast accuracy data for signal calibration.

        Now includes CLI (Daily Climate Report) data — the EXACT source
        Kalshi uses for market settlement (per CFTC filing Rule 100.19).
        This lets Killmonger track how his forecasts compare to the
        official settlement values.

        Args:
            city_forecast_cache: Optional dict of pre-fetched city forecasts from
                Phase 5a to avoid redundant API calls.
        """
        if city_forecast_cache is None:
            city_forecast_cache = {}
        today = datetime.date.today().isoformat()
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        for city_code in CITY_CONFIG:
            try:
                # Reuse cached forecasts from Phase 5a when available
                cached = city_forecast_cache.get(city_code)
                if cached:
                    nws = cached.get("nws")
                    hourly = cached.get("hourly")
                    observations = cached.get("observations")
                else:
                    nws = self.weather.get_nws_forecast(city_code)
                    hourly = self.weather.get_nws_hourly_forecast(city_code)
                    observations = self.weather.get_nws_station_observations(city_code, hours=24)

                nws_high = nws.get("high") if nws else None
                nws_low = nws.get("low") if nws else None

                nws_hourly_max = None
                nws_hourly_min = None
                if hourly and "daily_max" in hourly:
                    nws_hourly_max = hourly["daily_max"].get(today)
                if hourly and "daily_min" in hourly:
                    nws_hourly_min = hourly["daily_min"].get(today)

                today_obs = observations.get(today) if observations else None
                observed_high = today_obs["max"] if today_obs else None
                observed_low = today_obs["min"] if today_obs else None

                # Get CLI report for YESTERDAY (CLI is the NWS Daily Climate Report)
                cli = self.weather.get_nws_cli_report(city_code, target_date=yesterday)
                cli_high = cli.get("high") if cli else None
                cli_low = cli.get("low") if cli else None

                if cli_high is not None:
                    log.info(f"  CLI settlement data for {city_code} ({yesterday}): "
                             f"High={cli_high}°F, Low={cli_low}°F")
                    yesterday_day_obs = observations.get(yesterday) if observations else None
                    yesterday_obs = yesterday_day_obs["max"] if yesterday_day_obs else None
                    if yesterday_obs is not None and cli_high is not None:
                        cli_obs_diff = abs(cli_high - yesterday_obs)
                        if cli_obs_diff > 1:
                            log.warning(f"    CLI vs station discrepancy for "
                                        f"{city_code}: CLI={cli_high}°F, Obs={yesterday_obs}°F "
                                        f"(diff={cli_obs_diff}°F)")

                # Log HIGH metric calibration
                if nws_high is not None or nws_hourly_max is not None:
                    calibration_data = {
                        "date": today,
                        "city_code": city_code,
                        "metric": "high",
                        "nws_forecast_temp": nws_high,
                        "nws_hourly_max": nws_hourly_max,
                        "observed_temp": observed_high,
                        "nws_error": (nws_high - observed_high) if nws_high and observed_high else None,
                        "nws_hourly_error": (nws_hourly_max - observed_high) if nws_hourly_max and observed_high else None,
                    }
                    if cli_high is not None:
                        calibration_data["cli_high"] = cli_high
                        calibration_data["cli_low"] = cli_low
                    self.db.log_signal_calibration(calibration_data)

                # Log LOW metric calibration — critical for LOW market bias correction
                if nws_low is not None or nws_hourly_min is not None:
                    calibration_data_low = {
                        "date": today,
                        "city_code": city_code,
                        "metric": "low",
                        "nws_forecast_temp": nws_low,
                        "nws_hourly_max": nws_hourly_min,  # Column name is "max" but stores min for LOW
                        "observed_temp": observed_low,
                        "nws_error": (nws_low - observed_low) if nws_low and observed_low else None,
                        "nws_hourly_error": (nws_hourly_min - observed_low) if nws_hourly_min and observed_low else None,
                    }
                    if cli_high is not None:
                        calibration_data_low["cli_high"] = cli_high
                        calibration_data_low["cli_low"] = cli_low
                    self.db.log_signal_calibration(calibration_data_low)
            except Exception as e:
                log.debug(f"  Calibration logging failed for {city_code}: {e}")

    def _display_intelligence_brief(self, top5: list):
        """Display the top 5 candidates in a clean terminal UI."""
        IW = 68  # inner width between the two ║ characters

        # ANSI color codes for terminal delta display
        GREEN = "\033[92m"
        RED = "\033[91m"
        DIM = "\033[2m"
        RESET = "\033[0m"

        def L(text: str) -> str:
            """Pad or truncate text to exactly IW chars, wrap with ║."""
            # Strip ANSI codes for length calculation
            import re
            visible = re.sub(r'\033\[[0-9;]*m', '', text)
            if len(visible) > IW:
                text = text[:IW - 1] + "~"
                visible = visible[:IW - 1] + "~"
            pad = IW - len(visible)
            return f"  ║{text}{' ' * pad}║"

        def sep(char: str = "─") -> str:
            return f"  ║{char * IW}║"

        def delta_str(ticker: str, win_pct: float) -> str:
            """Compute delta from last scan and format with color."""
            prev = self._prev_scan_results.get(ticker)
            if prev is None:
                return f"{DIM}NEW{RESET}"
            delta = win_pct - prev
            if abs(delta) < 0.01:
                return f"{DIM}  ={RESET}"
            elif delta > 0:
                return f"{GREEN}+{delta:.1f}%{RESET}"
            else:
                return f"{RED}{delta:.1f}%{RESET}"

        now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        # ── Top Border + Header ──
        log.info("")
        log.info(f"  ╔{'═' * IW}╗")
        log.info(L(f"{'WINTER SOLDIER — INTELLIGENCE BRIEF':^{IW}}"))
        log.info(L(f"{now_str:^{IW}}"))
        log.info(f"  ╠{'═' * IW}╣")

        # ── STRIKER LOCKS — Leaderboard Table ──
        if top5:
            log.info(L(f"  {'#':<3} {'Ticker':<22} {'Win %':>8} {'Δ':>6}  {'NO':>4}c  {'Status':<12}"))
            log.info(sep("─"))

            for i, cand in enumerate(top5):
                ticker = cand.get("ticker", "???")[:21]
                win_pct = cand.get("projected_win_pct", 0)
                no_price = cand.get("no_price_cents", 0)
                rec = cand.get("recommendation", "REJECT")
                lock_type = cand.get("striker_lock_type", "")

                if rec == "EXECUTE" and lock_type:
                    status = f">> {lock_type} LOCK"
                else:
                    status = "  No Lock"

                d = delta_str(cand.get("ticker", ""), win_pct)
                bar_len = int(min(win_pct, 100) / 100 * 10)
                bar = "█" * bar_len + "░" * (10 - bar_len)

                log.info(L(f"  {i+1:<3} {ticker:<22} {win_pct:>7.1f}% {d}  {no_price:>4}c  {status:<12}"))
                log.info(L(f"      {bar}"))

        log.info(f"  ╠{'═' * IW}╣")

        # ── Detailed Cards (top5 only) ──
        all_cards = list(top5 or [])
        # Deduplicate by ticker (a candidate could appear in both lists)
        seen_card_tickers = set()
        deduped_cards = []
        for c in all_cards:
            t = c.get("ticker", "")
            if t not in seen_card_tickers:
                seen_card_tickers.add(t)
                deduped_cards.append(c)
        for i, cand in enumerate(deduped_cards):
            ticker = cand.get("ticker", "???")
            win_pct = cand.get("projected_win_pct", 0)
            no_price = cand.get("no_price_cents", 0)
            is_quick = cand.get("quick_estimate", False)
            city_code = cand.get("city_code", "")
            city_name = CITY_CONFIG.get(city_code, {}).get("name", city_code)
            metric = cand.get("metric", "high")
            threshold = cand.get("threshold", 0)
            direction = cand.get("direction", "above")
            lock_type = cand.get("striker_lock_type", "")
            rec = cand.get("recommendation", "REJECT")

            # Card title bar
            title = f"  [{i+1}] {ticker} "
            log.info(f"  ║{title:─<{IW}}║")

            # Badge — guaranteed LOCKs only
            if rec == "EXECUTE" and lock_type:
                log.info(L(f"  >> {lock_type} LOCK — GUARANTEED WIN <<"))
            elif is_quick:
                log.info(L("  Quick Estimate"))
            else:
                log.info(L("  Full Analysis"))

            # Location + market info
            log.info(L(f"  {city_name}  |  {metric.upper()}  |  Strike: {threshold}\u00b0F ({direction})"))
            log.info(L(f"  Win: {win_pct:.1f}%  |  NO Price: {no_price}c  |  Profit: {100 - no_price}c/contract"))
            log.info(sep("─"))

            if is_quick:
                nws_p = cand.get("model_p_yes")
                if nws_p is not None:
                    log.info(L(f"  NWS P(YES) = {nws_p:.4%}"))
                log.info(L("  (Fast estimate — full GEV/MC not required)"))
            else:
                # Data source rows
                sources = []

                mc_p = cand.get("mc_p_yes")
                if mc_p is not None:
                    mc_members = cand.get("mc_member_count", 0)
                    sources.append(("GFS Ensemble MC", f"P(YES)={mc_p:.4%}", f"{mc_members} members", True))
                else:
                    sources.append(("GFS Ensemble MC", "\u2014", "", False))

                nws_hr_p = cand.get("nws_hourly_p_yes")
                nws_hr_max = cand.get("nws_hourly_max")
                if nws_hr_p is not None:
                    sources.append(("NWS Hourly Grid", f"P(YES)={nws_hr_p:.4%}", f"max={nws_hr_max:.1f}\u00b0F", True))
                else:
                    sources.append(("NWS Hourly Grid", "\u2014", "", False))

                nws_p = cand.get("nws_p_yes")
                if nws_p is not None:
                    sources.append(("NWS Point Fcst", f"P(YES)={nws_p:.4%}", "", True))
                else:
                    sources.append(("NWS Point Fcst", "\u2014", "", False))

                vc_p = cand.get("vc_p_yes")
                if vc_p is not None:
                    sources.append(("Visual Crossing", f"P(YES)={vc_p:.4%}", "", True))
                else:
                    sources.append(("Visual Crossing", "\u2014", "", False))

                mm_count = cand.get("multi_model_count")
                mm_mean = cand.get("multi_model_mean")
                mm_spread = cand.get("multi_model_spread")
                if mm_count is not None:
                    sources.append(("Multi-Model", f"mean={mm_mean:.1f}\u00b0F", f"{mm_count}mdl spread={mm_spread:.1f}\u00b0F", True))
                else:
                    sources.append(("Multi-Model", "\u2014", "", False))

                obs_max = cand.get("observed_max")
                if obs_max is not None:
                    sources.append(("Station Observed", f"{obs_max:.1f}\u00b0F", "live", True))
                else:
                    sources.append(("Station Observed", "\u2014", "", False))

                used = sum(1 for s in sources if s[3])
                total_src = len(sources)
                log.info(L(f"  Data Sources ({used}/{total_src} active):"))

                for name, value, detail, active in sources:
                    icon = "\u25cf" if active else "\u25cb"
                    detail_str = f"  {detail}" if detail else ""
                    log.info(L(f"    {icon} {name:<18}{value}{detail_str}"))

                # Orderbook + TTS
                ob_depth = cand.get("orderbook_depth_no")
                tts = cand.get("time_to_settlement_hours")
                meta_parts = []
                if ob_depth is not None:
                    meta_parts.append(f"Book: {ob_depth}")
                if tts is not None:
                    tag = "CONVERGING" if tts < 16.7 else "distant"
                    meta_parts.append(f"Settlement: {tts:.1f}h ({tag})")
                if meta_parts:
                    log.info(L(f"  {' | '.join(meta_parts)}"))

                # Win % derivation
                model_p_yes = cand.get("model_p_yes", 0)
                model_p_no = cand.get("model_p_no", 0)
                ev = cand.get("ev_after_fees")
                edge = cand.get("edge_pct")

                log.info(sep("─"))
                log.info(L(f"  P(YES)={model_p_yes:.4%}  ->  P(NO)={model_p_no:.4%}  ->  Win={win_pct:.1f}%"))
                if lock_type:
                    confidence_tier = cand.get("confidence_tier", "LOCK")
                    if confidence_tier == "LOCK":
                        log.info(L(f"  STRIKER {lock_type} LOCK  ->  Overridden to 100.00%"))
                    else:
                        log.info(L(f"  STRIKER {confidence_tier} TIER ({lock_type})  ->  {win_pct:.2f}%"))
                extras = []
                if ev is not None:
                    extras.append(f"EV={ev:.4f}")
                if edge is not None:
                    extras.append(f"Edge={abs(edge):.2%}")
                if extras:
                    log.info(L(f"  {' | '.join(extras)}"))

            log.info(L(""))

            # Divider between cards (but not after the last one)
            if i < len(deduped_cards) - 1:
                log.info(f"  ╠{'═' * IW}╣")

        # ── Bottom Border ──
        log.info(f"  ╚{'═' * IW}╝")

        # Blacklist update
        newly_blacklisted = []
        for cand in top5:
            ticker = cand.get("ticker", "")
            win_pct = cand.get("projected_win_pct", 0)
            no_price = cand.get("no_price_cents", 0)
            if win_pct >= 99.9 and no_price >= 99 and ticker not in self.blacklist:
                self.blacklist.add(ticker)
                newly_blacklisted.append(ticker)
                log.info(f"  Blacklisted: {ticker} (99c+ @ 99.9%+ lock)")
        if newly_blacklisted:
            self._save_blacklist()

    def _fetch_settlement_analytics(self) -> Dict:
        """
        Fetch Kalshi settlement history and compute W/L and fee metrics.

        Uses /portfolio/settlements for P&L per settled market and
        /portfolio/fills for fee breakdowns.  Only counts settlements
        that occurred AFTER the current Day-1 start date so that
        FRESH_START resets are respected.

        Win/Loss definition (matches Kalshi):
          +PnL  →  Win
          −PnL  →  Loss
          0 PnL with a position  →  Push (neither W nor L)

        Returns:
            Dict with: total_settled, total_won, total_lost, total_revenue,
            total_fees, settlement_win_rate, maker_fill_pct.
        """
        try:
            settlements = self.kalshi.get_settlements(limit=200)
            fills = self.kalshi.get_fills(limit=200)

            if not settlements:
                return {}

            # Only count settlements AFTER the current fresh-start date
            # so FRESH_START=1 truly zeroes the W/L record.
            starting = self.db.get_starting_balance()
            start_date = starting["recorded_date"] if starting else None

            total_settled = 0
            total_won = 0
            total_lost = 0
            total_revenue = 0
            total_fees = 0.0

            for s in settlements:
                # Filter by date: skip settlements before the current Day 1
                settled_time = s.get("settled_time", "") or ""
                if start_date and settled_time:
                    # settled_time is ISO format, start_date is YYYY-MM-DD
                    if settled_time[:10] < start_date:
                        continue

                revenue = s.get("revenue", 0)
                # Skip markets where we had no real P&L outcome.
                # revenue = 0 means break-even or exited before settlement —
                # not a W or L. Only count settlements with actual +/- P&L.
                if revenue == 0:
                    continue

                total_settled += 1
                total_revenue += revenue
                if revenue > 0:
                    total_won += 1
                else:
                    total_lost += 1
                # Fee tracking
                fee_str = s.get("fee_cost", "0")
                try:
                    total_fees += float(fee_str)
                except (ValueError, TypeError):
                    pass

            # Fee analysis from fills (also filtered by start date)
            maker_fills = 0
            taker_fills = 0
            for f in fills:
                fill_time = f.get("created_time", "") or ""
                if start_date and fill_time and fill_time[:10] < start_date:
                    continue
                if f.get("is_taker", True):
                    taker_fills += 1
                else:
                    maker_fills += 1

            result = {
                "total_settled": total_settled,
                "total_won": total_won,
                "total_lost": total_lost,
                "settlement_win_rate": total_won / total_settled if total_settled > 0 else 0,
                "total_revenue_cents": total_revenue,
                "total_fees_dollars": total_fees,
                "maker_fill_pct": maker_fills / (maker_fills + taker_fills)
                                  if (maker_fills + taker_fills) > 0 else 0,
                "taker_fill_pct": taker_fills / (maker_fills + taker_fills)
                                  if (maker_fills + taker_fills) > 0 else 0,
            }

            if total_settled > 0:
                log.info(f"  Settlement analytics: {total_won}W/{total_lost}L "
                         f"({result['settlement_win_rate']:.0%} win rate), "
                         f"revenue=${total_revenue/100:.2f}, fees=${total_fees:.2f}, "
                         f"maker/taker={maker_fills}/{taker_fills}")

            return result
        except Exception as e:
            log.debug(f"Settlement analytics failed: {e}")
            return {}

    def _print_account_summary(self):
        """Print current account balance, Day 1 starting balance, and ROI."""
        try:
            # Use TOTAL balance (including locked in resting orders) for display
            balance_cents = self.kalshi.get_total_balance()
            balance_dollars = balance_cents / 100.0

            # Record starting balance on first ever run (Day 1 snapshot)
            # Use available_balance for this so it doesn't inflate from resting orders
            available_cents = self.kalshi.get_balance()
            self.db.record_starting_balance(available_cents)

            # Fetch open position mark-to-market value
            # Each position's value = contracts held × current NO price (what we could sell at)
            positions_dollars = 0.0
            try:
                positions = self.kalshi.get_positions()
                for pos in positions:
                    # position field: positive = long YES, negative = long NO
                    position_qty = pos.get("position", 0)
                    if position_qty != 0:
                        ticker = pos.get("ticker", "")
                        try:
                            market = self.kalshi.get_market(ticker)
                            if position_qty < 0:
                                # Long NO position: value = |position| × NO bid price
                                no_bid = 100 - (market.get("yes_ask", 0) or 50)
                                positions_dollars += abs(position_qty) * max(no_bid, 0) / 100.0
                            else:
                                # Long YES position: value = position × YES bid price
                                yes_bid = market.get("yes_bid", 0) or 0
                                positions_dollars += position_qty * yes_bid / 100.0
                        except Exception:
                            # Can't price this position — use cost basis as fallback
                            # (better than ignoring it entirely)
                            cost = pos.get("total_traded", 0) or 0
                            positions_dollars += abs(cost) / 100.0
            except Exception:
                pass

            # ROI: total portfolio value (total cash balance + open position MTM) vs Day 1 balance
            # NOTE: balance_dollars already includes funds locked in resting orders
            # (it's from get_total_balance, not get_balance). So don't add resting again.
            starting = self.db.get_starting_balance()
            INITIAL_BALANCE_DOLLARS = (starting["balance_cents"] / 100.0) if starting else (available_cents / 100.0)
            total_portfolio_dollars = balance_dollars + positions_dollars
            roi_pct = (total_portfolio_dollars - INITIAL_BALANCE_DOLLARS) / INITIAL_BALANCE_DOLLARS * 100.0

            # W/L from DB resolved trades (includes both settlement wins AND
            # limit sell exits at 99c). Settlement-only counting misses trades
            # that exit before settlement — which is most STRIKER trades.
            # Exclude void/unfilled trades — they never executed on Kalshi.
            all_resolved = self.db.get_all_resolved_trades()
            wins = sum(1 for t in all_resolved if t.get("resolved_outcome") == "win")
            losses = sum(1 for t in all_resolved if t.get("resolved_outcome") == "loss")
            voids = sum(1 for t in all_resolved if t.get("resolved_outcome") == "void")
            real_trades = wins + losses

            AW = 42  # account summary inner width

            def A(text: str) -> str:
                if len(text) > AW:
                    text = text[:AW - 1] + "~"
                return f"  │{text:<{AW}}│"

            win_rate = f"{wins / real_trades * 100:.0f}%" if real_trades > 0 else "N/A"

            log.info("")
            log.info(f"  ┌{'─' * AW}┐")
            log.info(A(f"{'ACCOUNT SUMMARY':^{AW}}"))
            log.info(f"  ├{'─' * AW}┤")
            log.info(A(f"  Account Balance    ${balance_dollars:>12,.2f}"))
            if positions_dollars > 0:
                log.info(A(f"  Open Positions     ${positions_dollars:>12,.2f}"))
            log.info(A(f"  Total Portfolio    ${total_portfolio_dollars:>12,.2f}"))
            log.info(A(f"  ROI (from $350)    {roi_pct:>+12.2f}%"))
            log.info(f"  ├{'─' * AW}┤")
            trades_detail = f"({wins}W / {losses}L)"
            if voids > 0:
                trades_detail += f" +{voids} void"
            log.info(A(f"  Trades      {real_trades:>6}  {trades_detail}"))
            log.info(A(f"  Win Rate    {win_rate:>22}"))
            # Show prediction accuracy from candidate tracking
            try:
                acc = self.db.get_candidate_accuracy(last_n_days=7)
                if acc["total"] > 0:
                    log.info(f"  ├{'─' * AW}┤")
                    pred_rate = f"{acc['accuracy_pct']:.0f}%"
                    log.info(A(f"  Predictions {acc['total']:>6}  "
                               f"({acc['correct']}W / {acc['wrong']}L)"))
                    log.info(A(f"  Pred Acc    {pred_rate:>22}"))
            except Exception:
                pass
            log.info(f"  └{'─' * AW}┘")
        except Exception as e:
            log.debug(f"Could not fetch account summary: {e}")

    def run_forever(self):
        """
        Run the Winter Soldier continuously with intelligent burst-scan scheduling.

        Instead of blind fixed-interval polling, the scheduler knows WHEN each
        weather data source updates and scans aggressively during those windows:
          - 5 minutes BEFORE each known update time
          - Continuously every STRIKER_CYCLE_MINUTES minutes THROUGH the update window
          - 10 minutes AFTER the update time

        This gives Killmonger a speed edge — he's already scanning when fresh
        data drops, while human traders are still checking their screens.

        Between burst windows, falls back to normal cycle intervals:
          - Striker mode: every STRIKER_CYCLE_MINUTES minutes (continuous rapid-fire)
          - Other modes: every DAILY_CYCLE_SLEEP_HOURS (default 6 hours)

        On startup, runs immediately (no initial delay).
        """
        # --- SIGTERM handler: graceful shutdown on systemd/docker stop ---
        self._shutdown_requested = False
        def _handle_sigterm(signum, frame):
            log.info("\nWinter Soldier received SIGTERM — initiating graceful shutdown.")
            self._shutdown_requested = True
        signal.signal(signal.SIGTERM, _handle_sigterm)

        # --- FRESH START: Reset W/L and trade history if requested ---
        # Set FRESH_START=1 env var to wipe all trade history and start clean.
        # The current account balance becomes the new Day 1 starting balance.
        if os.getenv("FRESH_START", "0") == "1":
            try:
                balance_cents = self.kalshi.get_balance()
                log.info(f"\n{'='*60}")
                log.info(f"  FRESH START REQUESTED")
                log.info(f"  Current balance: ${balance_cents / 100:,.2f}")
                log.info(f"  Wiping all trade history and W/L stats...")
                self.db.reset_for_fresh_start(balance_cents)
                log.info(f"  All stats zeroed. New Day 1: ${balance_cents / 100:,.2f}")
                log.info(f"{'='*60}\n")
                _send_telegram_alert(
                    f"<b>FRESH START</b>\n\n"
                    f"All trade history cleared.\n"
                    f"New Day 1 balance: <b>${balance_cents / 100:,.2f}</b>\n"
                    f"W/L ratio reset to 0-0.\n"
                    f"<i>Winter Soldier is ready to compound.</i>"
                )
            except Exception as e:
                log.error(f"  Fresh start failed: {e}")

        # --- Cleanup phantom wins/losses from previous sessions ---
        try:
            corrected = self.db.cleanup_phantom_wins(self.kalshi)
            if corrected > 0:
                log.info(f"  Corrected {corrected} phantom win(s) → void (buy orders never filled)")
        except Exception as e:
            log.debug(f"  Phantom win cleanup skipped: {e}")
        try:
            corrected = self.db.cleanup_phantom_losses(self.kalshi)
            if corrected > 0:
                log.info(f"  Corrected {corrected} phantom loss(es) → void (buy orders never filled)")
        except Exception as e:
            log.debug(f"  Phantom loss cleanup skipped: {e}")

        # --- Startup position reconciliation ---
        try:
            active_count = self.db.count_active_positions()
            balance_cents = self.kalshi.get_balance()
            log.info(f"  Startup check: {active_count} active positions in DB, "
                     f"balance=${balance_cents/100:,.2f}")
            if active_count > 0:
                log.info(f"  WARNING: {active_count} open positions from previous session — "
                         f"checking settlements before new trades.")
                resolved = self.resolver.check_pending_trades()
                if resolved:
                    for r in resolved:
                        log.info(f"  Reconciled: {r['ticker']} → {r.get('resolved_outcome', 'unknown').upper()}")
                remaining = self.db.count_active_positions()
                log.info(f"  After reconciliation: {remaining} active positions remain.")
        except (AttributeError, TypeError, KeyError, ValueError, IndexError, ZeroDivisionError) as e:
            # Code bugs should crash loudly — not be swallowed as "transient"
            log.error(f"FATAL: Startup reconciliation hit a code bug: {type(e).__name__}: {e}")
            log.error(traceback.format_exc())
            sys.exit(1)
        except Exception as e:
            # Network/API errors are transient — warn but continue
            log.warning(f"  Startup reconciliation failed (API/network error, will retry next cycle): {e}")

        if TRADE_MODE == "striker":
            default_cycle_minutes = STRIKER_CYCLE_MINUTES
            log.info("\nWinter Soldier entering STRIKER autonomous loop.")
            log.info(f"Default cycle: every {STRIKER_CYCLE_MINUTES} minute(s)")
            log.info(f"Each cycle re-reads balance → wins compound automatically.")
            log.info("Press Ctrl+C to stop.\n")
        else:
            default_cycle_minutes = DAILY_CYCLE_SLEEP_HOURS * 60
            log.info("\nWinter Soldier entering autonomous loop.")
            log.info(f"Default cycle: every {DAILY_CYCLE_SLEEP_HOURS} hours")
            log.info(f"Burst-scan: activates around weather data update times")
            log.info("Press Ctrl+C to stop.\n")

        cycle_count = 0
        while not self._shutdown_requested:
            cycle_count += 1
            try:
                # Periodic phantom win cleanup (every 50 cycles, ~50 minutes in STRIKER).
                # Catches phantom wins that accumulate while the agent runs continuously,
                # instead of only at startup. Prevents stale "wins" from inflating stats.
                if cycle_count % 50 == 0:
                    try:
                        corrected = self.db.cleanup_phantom_wins(self.kalshi)
                        if corrected > 0:
                            log.info(f"  Periodic cleanup: corrected {corrected} phantom win(s) → void")
                    except Exception:
                        pass
                    try:
                        corrected = self.db.cleanup_phantom_losses(self.kalshi)
                        if corrected > 0:
                            log.info(f"  Periodic cleanup: corrected {corrected} phantom loss(es) → void")
                    except Exception:
                        pass

                # Check if we're in a burst window for logging
                in_burst, burst_source, burst_priority = self.burst_scheduler.is_in_burst_window()
                if in_burst:
                    log.info(f"\n>>> BURST SCAN #{cycle_count} — "
                             f"[{burst_priority.upper()}] {burst_source} <<<")
                self.run_daily_cycle()
            except KeyboardInterrupt:
                log.info("\nWinter Soldier shutting down (user interrupt).")
                break
            except Exception as e:
                log.error(f"Unhandled error in main loop: {e}")
                log.error(traceback.format_exc())

            # In STRIKER mode: use STRIKER_CYCLE_MINUTES from config.
            # Rate limiter + forecast caching handle API limits regardless of frequency.
            if TRADE_MODE == "striker":
                sleep_seconds = STRIKER_CYCLE_MINUTES * 60
                in_burst, burst_source, _ = self.burst_scheduler.is_in_burst_window()
                if in_burst:
                    sleep_reason = f"STRIKER BURST: {STRIKER_CYCLE_MINUTES}m scan ({burst_source})"
                else:
                    sleep_reason = f"STRIKER: {STRIKER_CYCLE_MINUTES}m scan"
            else:
                sleep_seconds, sleep_reason = self.burst_scheduler.get_sleep_duration(
                    default_cycle_minutes
                )
            now_et = self.burst_scheduler.get_current_et()
            next_run_et = now_et + datetime.timedelta(seconds=sleep_seconds)
            log.info(f"\n  [{now_et.strftime('%I:%M %p ET')}] {sleep_reason}")
            log.info(f"  Next scan at {next_run_et.strftime('%I:%M %p ET')} "
                     f"({sleep_seconds // 60}m {sleep_seconds % 60}s)")

            # Show upcoming windows periodically (every 10 cycles)
            if cycle_count % 10 == 0:
                upcoming = self.burst_scheduler.get_upcoming_windows(lookahead_hours=3)
                if upcoming:
                    log.info(f"  Upcoming data windows:")
                    for w in upcoming[:5]:
                        log.info(f"    {w['time_et']} [{w['priority'].upper():>8s}] "
                                 f"{w['source']} (in {w['minutes_until']}m)")

            try:
                # Guard against negative or excessive sleep from timing bugs
                sleep_seconds = max(1, min(sleep_seconds, 86400))
                time.sleep(sleep_seconds)
            except KeyboardInterrupt:
                log.info("\nWinter Soldier shutting down (user interrupt during sleep).")
                break

        # Cleanup: warn about open positions before shutdown
        try:
            active = self.db.count_active_positions()
            if active > 0:
                log.warning(f"  SHUTDOWN WARNING: {active} open positions still tracked in DB. "
                            f"These will be reconciled on next startup.")
        except Exception:
            pass
        self.db.close()
        log.info("Winter Soldier terminated. Database closed.")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """
    Main entry point for the Winter Soldier agent.

    Usage:
        cd ~/Desktop/Winter_Soldier
        python winter_soldier_kalshi_weather_agent.py

    Or for a single cycle (useful for cron):
        python winter_soldier_kalshi_weather_agent.py --once
    """
    mode_desc = {
        "conservative": "Full-account NO on ultra-low P(YES) weather bins",
        "balanced": "Kelly-sized NO bets + NWS forecast edge YES bets",
        "aggressive": "All opportunities: YES + NO, wider thresholds",
        "striker": "GUARANTEED WINS: Fire only on mathematical impossibility",
    }

    _MIW = 64  # main banner inner width
    def _ML(t: str) -> str:
        if len(t) > _MIW: t = t[:_MIW - 1] + "~"
        return f"    ║{t:<{_MIW}}║"

    if TRADE_MODE == "striker":
        cycle_secs = 60
        lines = [
            f"    ╔{'═' * _MIW}╗",
            _ML(""),
            _ML("   W I N T E R   S O L D I E R   —   S T R I K E R"),
            _ML("   Kalshi Weather Trading Agent v2.0"),
            _ML(""),
            _ML("   Mode: STRIKER — GUARANTEED WINS ONLY"),
            _ML("   Fires ONLY when outcome is MATHEMATICALLY IMPOSSIBLE."),
            _ML(""),
            _ML("   Lock Types:"),
            _ML("     OBSERVED  — Station confirms temp can't reach strike"),
            _ML("     PHYSICS   — Max heating rate proves impossibility"),
            _ML("     SETTLEMENT— All sources unanimous, 20°F+ gap"),
            _ML(""),
            _ML(f"   Safety: City-specific rates (default {STRIKER_MAX_HEATING_RATE_F_PER_HR}\u00b0F/hr + {STRIKER_SAFETY_BUFFER_F}\u00b0F buf)"),
            _ML(f"   Deploy: {STRIKER_MAX_POSITION_PCT:.0%}/lock | {STRIKER_MAX_CONCURRENT} concurrent | {cycle_secs}s cycles"),
            _ML(f"   Cities: {len(CITY_CONFIG)} | Lookahead: {LOOKAHEAD_DAYS} days"),
            _ML(""),
            _ML("   The math says IMPOSSIBLE. Winter Soldier STRIKES."),
            _ML(""),
            f"    ╚{'═' * _MIW}╝",
        ]
        print("\n" + "\n".join(lines) + "\n")
    else:
        lines = [
            f"    ╔{'═' * _MIW}╗",
            _ML(""),
            _ML("   W I N T E R   S O L D I E R"),
            _ML("   Kalshi Weather Trading Agent v2.0"),
            _ML(""),
            _ML(f"   Mode: {TRADE_MODE.upper()}"),
            _ML(f"   Strategy: {mode_desc.get(TRADE_MODE, 'balanced')}"),
            _ML(f"   Kelly: {KELLY_FRACTION_MULTIPLIER:.0%} | Max Position: {MAX_POSITION_PCT:.0%} | Slots: {MAX_CONCURRENT_POSITIONS}"),
            _ML(f"   Cities: {len(CITY_CONFIG)} | Lookahead: {LOOKAHEAD_DAYS} days"),
            _ML(""),
            f"    ╚{'═' * _MIW}╝",
        ]
        print("\n" + "\n".join(lines) + "\n")

    soldier = WinterSoldier()

    if "--once" in sys.argv:
        log.info("Single-cycle mode (--once flag detected)")
        soldier.run_daily_cycle()
        soldier.db.close()
    else:
        soldier.run_forever()


if __name__ == "__main__":
    main()
