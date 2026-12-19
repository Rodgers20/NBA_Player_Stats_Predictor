#!/usr/bin/env python3
"""
Collect 1st-Quarter Stats via NBA API
=======================================
Reads Game_IDs from data/player_game_logs.csv (or Kaggle cache),
calls BoxScoreTraditionalV3 with StartPeriod=1 & EndPeriod=1 for each,
and saves player Q1 stats to data/player_q1_stats.csv.

Run once (takes 20-60 min for 3 seasons of games due to rate-limiting):
    python scripts/collect_q1_stats.py

Re-run to pick up new games (skips already-fetched game IDs):
    python scripts/collect_q1_stats.py
"""

import sys
import time
import logging
import random
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_CSV = DATA_DIR / "player_q1_stats.csv"

# Rate-limit: 1 req every 1.5-2.5 s keeps us under NBA.com's throttle
_MIN_DELAY = 1.5
_MAX_DELAY = 2.5

CUSTOM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/121.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def _get_game_ids() -> list[str]:
    """Return sorted unique game IDs from the player game logs."""
    from utils.kaggle_loader import load_player_game_logs
    df = load_player_game_logs()
    ids = df["Game_ID"].dropna().astype(str).unique().tolist()
    # NBA game IDs are 10-digit strings — pad if needed
    ids = [gid.zfill(10) for gid in ids if gid.strip()]
    logger.info(f"Found {len(ids)} unique games in game logs")
    return sorted(ids)


def _already_fetched() -> set[str]:
    """Return set of game IDs already in the output CSV."""
    if not OUTPUT_CSV.exists():
        return set()
    try:
        df = pd.read_csv(OUTPUT_CSV, usecols=["Game_ID"])
        return set(df["Game_ID"].astype(str).unique())
    except Exception:
        return set()


def _fetch_q1(game_id: str) -> pd.DataFrame | None:
    """Call BoxScoreTraditionalV3 for period 1 and return player rows."""
    from nba_api.stats.endpoints import BoxScoreTraditionalV3

    try:
        result = BoxScoreTraditionalV3(
            game_id=game_id,
            start_period=1,
            end_period=1,
            range_type=0,
            start_range=0,
            end_range=0,
            headers=CUSTOM_HEADERS,
            timeout=30,
        )
        df = result.player_stats.get_data_frame()
        if df.empty:
            return None

        # Build PLAYER_NAME from firstName + familyName
        df["PLAYER_NAME"] = (df["firstName"].str.strip() + " " + df["familyName"].str.strip())

        keep = {
            "gameId":               "Game_ID",
            "PLAYER_NAME":          "PLAYER_NAME",
            "points":               "PTS_Q1",
            "assists":              "AST_Q1",
            "reboundsTotal":        "REB_Q1",
            "steals":               "STL_Q1",
            "blocks":               "BLK_Q1",
            "threePointersMade":    "FG3M_Q1",
            "fieldGoalsMade":       "FGM_Q1",
            "fieldGoalsAttempted":  "FGA_Q1",
            "freeThrowsMade":       "FTM_Q1",
            "turnovers":            "TOV_Q1",
            "minutes":              "MIN_Q1",
        }
        cols = [c for c in keep if c in df.columns]
        out = df[cols].rename(columns=keep)
        out["Game_ID"] = game_id
        return out

    except Exception as e:
        logger.warning(f"  Failed {game_id}: {e}")
        return None


def main():
    game_ids = _get_game_ids()
    done = _already_fetched()
    pending = [g for g in game_ids if g not in done]

    logger.info(f"Already fetched: {len(done)}  |  To fetch: {len(pending)}")
    if not pending:
        logger.info("Nothing to do — all games already collected.")
        return

    rows: list[pd.DataFrame] = []
    for i, gid in enumerate(pending, 1):
        logger.info(f"[{i}/{len(pending)}] Fetching Q1 for game {gid}")
        result = _fetch_q1(gid)
        if result is not None:
            rows.append(result)

        # Save every 50 games so a crash doesn't lose all progress
        if rows and i % 50 == 0:
            _flush(rows)
            rows = []

        time.sleep(random.uniform(_MIN_DELAY, _MAX_DELAY))

    if rows:
        _flush(rows)

    total = len(_already_fetched())
    logger.info(f"Done. Total games in {OUTPUT_CSV.name}: {total}")


def _flush(rows: list[pd.DataFrame]):
    batch = pd.concat(rows, ignore_index=True)
    if OUTPUT_CSV.exists():
        batch.to_csv(OUTPUT_CSV, mode="a", header=False, index=False)
    else:
        batch.to_csv(OUTPUT_CSV, index=False)
    logger.info(f"  Saved {len(batch)} rows to {OUTPUT_CSV.name}")


if __name__ == "__main__":
    main()
