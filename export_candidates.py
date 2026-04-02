#!/usr/bin/env python3
"""
Export top 5 candidates to CSV with Kalshi settlement grading.

1. Connects to the live Winter Soldier database
2. Grades ALL ungraded candidates against Kalshi settlement results
3. Exports everything to CSV for analysis

Usage:
    cd ~/Desktop/Winter_Soldier   (or wherever your agent runs)
    python export_candidates.py

Requires: .env with KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PEM_PATH
Output:  data/candidates_graded.csv
"""

import os
import sys
import csv
import datetime
import sqlite3
from pathlib import Path

# Add project root to path so we can import the agent's Kalshi client
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

# --- Database ---
SCRIPT_DIR = Path(__file__).parent
DB_PATH = SCRIPT_DIR / "data" / "ws_export.db"
CSV_PATH = SCRIPT_DIR / "data" / "candidates_graded.csv"

# Try multiple possible names/locations
if not DB_PATH.exists() or DB_PATH.stat().st_size < 10000:
    candidates = [
        SCRIPT_DIR / "data" / "Winter_Soldier.db",
        SCRIPT_DIR / "data" / "winter_soldier_backup.db.zip",  # User's renamed original
    ]
    for alt in candidates:
        if alt.exists() and alt.stat().st_size > 10000:
            DB_PATH = alt
            break
    else:
        print(f"ERROR: No database with data found in {SCRIPT_DIR / 'data'}")
        print(f"  Checked: winter_soldier.db, Winter_Soldier.db, winter_soldier_backup.db.zip")
        sys.exit(1)

print(f"Database: {DB_PATH}")
conn = sqlite3.connect(str(DB_PATH))
conn.row_factory = sqlite3.Row
cursor = conn.cursor()

# --- Check what we have ---
cursor.execute("SELECT COUNT(*) FROM candidate_log")
total = cursor.fetchone()[0]
cursor.execute("SELECT COUNT(*) FROM candidate_log WHERE graded_outcome IS NOT NULL")
already_graded = cursor.fetchone()[0]
cursor.execute("SELECT COUNT(*) FROM candidate_log WHERE graded_outcome IS NULL")
ungraded = cursor.fetchone()[0]
print(f"Total candidates: {total}")
print(f"Already graded: {already_graded}")
print(f"Ungraded: {ungraded}")

# --- Grade ungraded candidates via Kalshi API ---
if ungraded > 0:
    print(f"\nGrading {ungraded} candidates against Kalshi settlements...")

    try:
        from winter_soldier_kalshi_weather_agent import KalshiAPIClient
        api_key = os.getenv("KALSHI_API_KEY_ID")
        pem_path = os.getenv("KALSHI_PRIVATE_KEY_PEM_PATH")
        kalshi_env = os.getenv("KALSHI_ENV", "prod")
        if not api_key or not pem_path:
            raise ValueError(
                "Missing KALSHI_API_KEY_ID or KALSHI_PRIVATE_KEY_PEM_PATH in .env"
            )
        kalshi = KalshiAPIClient(api_key, pem_path, kalshi_env)
        print(f"Kalshi API connected (env={kalshi_env}).")

        today = datetime.date.today().isoformat()
        cursor.execute(
            """SELECT id, ticker, target_date, projected_win_pct, recommendation
               FROM candidate_log
               WHERE graded_outcome IS NULL AND target_date < ?
               ORDER BY target_date""",
            (today,)
        )
        rows = cursor.fetchall()
        print(f"Candidates with past target dates to grade: {len(rows)}")

        graded_count = 0
        correct_count = 0
        wrong_count = 0
        errors = 0

        for row in rows:
            cid = row["id"]
            ticker = row["ticker"]
            try:
                market = kalshi.get_market(ticker)
                status = (market.get("status") or "").lower()
                result = market.get("result", "")

                if status not in ("settled", "closed", "finalized") or not result:
                    print(f"  {ticker}: not settled yet (status={status}, result={result})")
                    continue

                # Debug: show raw market data for first few
                if graded_count < 3:
                    print(f"  DEBUG {ticker}: status={status}, result='{result}', "
                          f"keys={[k for k in market.keys() if 'result' in k.lower() or 'settle' in k.lower()]}")

                # Striker always predicts NO
                is_no_win = result.lower() in ("no", "false", "0", "n")
                is_yes_win = result.lower() in ("yes", "true", "1", "y")

                if is_no_win:
                    outcome = "correct"
                    correct_count += 1
                elif is_yes_win:
                    outcome = "wrong"
                    wrong_count += 1
                else:
                    outcome = "void"

                # Try to get settlement revenue
                revenue = None
                try:
                    settlements = kalshi.get_settlements(limit=200)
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
                graded_count += 1
                symbol = "✓" if outcome == "correct" else ("✗" if outcome == "wrong" else "—")
                print(f"  {symbol} {ticker}: result={result} → {outcome}")

            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  ERROR {ticker}: {e}")

        conn.commit()
        total_decided = correct_count + wrong_count
        acc = (correct_count / total_decided * 100) if total_decided > 0 else 0
        print(f"\nGrading complete: {graded_count} graded")
        print(f"  Correct (NO won): {correct_count}")
        print(f"  Wrong (YES won):  {wrong_count}")
        print(f"  Accuracy: {acc:.1f}%")
        if errors:
            print(f"  API errors: {errors}")

    except ImportError as e:
        print(f"\nCould not import Kalshi client: {e}")
        print("Skipping grading — will export with current data.")
    except Exception as e:
        print(f"\nKalshi API grading failed: {e}")
        print("Skipping grading — will export with current data.")

# --- Export to CSV ---
print(f"\nExporting to {CSV_PATH}...")

cursor.execute("""
    SELECT
        id, scan_date, scan_time, ticker, city, metric, direction,
        threshold, target_date, no_price_cents, projected_win_pct,
        model_p_yes, model_p_no, mc_p_yes, nws_p_yes, nws_hourly_p_yes,
        vc_p_yes, multi_model_p_yes, observed_temp, nws_hourly_temp,
        lock_type, confidence_tier, recommendation, rejection_reason,
        brief_section, settled_result, settled_revenue, graded_outcome,
        graded_at, created_at
    FROM candidate_log
    ORDER BY scan_date, scan_time, ticker
""")

rows = cursor.fetchall()
columns = [desc[0] for desc in cursor.description]

with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    for row in rows:
        writer.writerow(list(row))

print(f"Exported {len(rows)} candidates to {CSV_PATH}")

# --- Summary stats ---
cursor.execute("""
    SELECT
        graded_outcome,
        COUNT(*) as count,
        AVG(projected_win_pct) as avg_win_pct,
        AVG(no_price_cents) as avg_no_price
    FROM candidate_log
    GROUP BY graded_outcome
""")
print("\n=== SUMMARY ===")
print(f"{'Outcome':<12} {'Count':>6} {'Avg Win%':>10} {'Avg NO¢':>8}")
print("-" * 40)
for row in cursor.fetchall():
    outcome = row[0] or "ungraded"
    print(f"{outcome:<12} {row[1]:>6} {row[2]:>9.1f}% {row[3]:>7.0f}c")

# Breakdown by brief section
cursor.execute("""
    SELECT brief_section, graded_outcome, COUNT(*)
    FROM candidate_log
    GROUP BY brief_section, graded_outcome
    ORDER BY brief_section, graded_outcome
""")
print("\n=== BY SECTION ===")
for row in cursor.fetchall():
    section = row[0] or "unknown"
    outcome = row[1] or "ungraded"
    print(f"  {section:<12} {outcome:<12} {row[2]}")

conn.close()
print(f"\nDone. CSV at: {CSV_PATH}")
