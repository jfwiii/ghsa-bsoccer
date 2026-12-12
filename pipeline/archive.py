"""
Season archive.

Every pipeline run copies the published artifacts into seasons/<label>/
(e.g. seasons/2025-26/ratings.json), so the last run of a season leaves its
final state behind. ghsa.net keeps no boys-soccer archive, so this is the
only record of past seasons' games (used to warm up Pi ratings and for
backtests).

An archived ratings.json carries every team's schedule with dates, venue and
GHSA-reported scores, so a season's games/teams tables can be rebuilt from it
(load_season_ratings) and re-modelled without scraping.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

SEASONS_DIR = Path("seasons")
PUBLIC_DIR = Path("public")
ARCHIVED_FILES = ("ratings.json", "bracket_odds.json", "brackets.json", "playoff_odds.json")


def season_end_year(today: Optional[date] = None) -> int:
    """Spring year of the season in progress (Aug–Dec belong to next spring)."""
    today = today or date.today()
    return today.year + 1 if today.month >= 8 else today.year


def season_label(end_year: Optional[int] = None) -> str:
    end_year = end_year or season_end_year()
    return f"{end_year - 1}-{end_year % 100:02d}"


# ---------------------------------------------------------------------------
# Past seasons on the site
# ---------------------------------------------------------------------------
# public/ratings.json etc. hold the current season. Past seasons are served
# from public/seasons/<label>/ and listed in public/seasons/index.json:
#   {"current": "2026-27", "archived": ["2025-26", ...]}   (newest first)

def public_season(public_dir: Path = PUBLIC_DIR) -> Optional[str]:
    """Season of the published ratings.json ("2025-26"), or None."""
    path = public_dir / "ratings.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text()).get("season")
    except (OSError, ValueError):
        return None


def write_season_index(public_dir: Path = PUBLIC_DIR) -> Path:
    current = public_season(public_dir)
    root = public_dir / "seasons"
    archived = sorted((d.name for d in root.glob("*") if (d / "ratings.json").exists()
                       and d.name != current), reverse=True) if root.exists() else []
    root.mkdir(parents=True, exist_ok=True)
    path = root / "index.json"
    path.write_text(json.dumps({"current": current, "archived": archived}, indent=1))
    return path


def roll_public_season(new_label: str, public_dir: Path = PUBLIC_DIR) -> Optional[Path]:
    """
    Before publishing `new_label` over a different season, keep the old one:
    copy its files to public/seasons/<old>/ so the site can still show it.
    """
    old = public_season(public_dir)
    if not old or old == new_label:
        return None
    dest = public_dir / "seasons" / old
    dest.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVED_FILES:
        src = public_dir / name
        if src.exists():
            shutil.copyfile(src, dest / name)
    log.info("kept %s on the site → %s", old, dest)
    write_season_index(public_dir)
    return dest


class publish_past_season:
    """
    Context manager for re-modelling a past season (--from-season) while the
    site shows a newer one: the run writes public/*.json as usual, and on exit
    those files move to public/seasons/<label>/ and the current season's
    files are put back.
    """

    def __init__(self, label: str, public_dir: Path = PUBLIC_DIR):
        self.label, self.public_dir = label, public_dir
        current = public_season(public_dir)
        self.active = bool(current) and current != label
        self._saved: dict[str, bytes] = {}

    def __enter__(self):
        if self.active:
            for name in ARCHIVED_FILES:
                src = self.public_dir / name
                if src.exists():
                    self._saved[name] = src.read_bytes()
        return self

    def __exit__(self, *exc):
        if not self.active:
            write_season_index(self.public_dir)
            return False
        dest = self.public_dir / "seasons" / self.label
        dest.mkdir(parents=True, exist_ok=True)
        for name in ARCHIVED_FILES:
            src = self.public_dir / name
            if exc[0] is None and src.exists():
                shutil.copyfile(src, dest / name)
            if name in self._saved:
                src.write_bytes(self._saved[name])
            elif src.exists():
                src.unlink()
        write_season_index(self.public_dir)
        if exc[0] is None:
            log.info("past season %s published to %s; current season restored", self.label, dest)
        return False


def archive_season(label: Optional[str] = None, public_dir: Path = PUBLIC_DIR,
                   seasons_dir: Path = SEASONS_DIR) -> Path:
    """Copy the current published artifacts to seasons/<label>/."""
    label = label or season_label()
    dest = seasons_dir / label
    dest.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVED_FILES:
        src = public_dir / name
        if src.exists():
            shutil.copyfile(src, dest / name)
    log.info("archived season artifacts → %s", dest)
    return dest


def load_season_ratings(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], dict]:
    """
    Rebuild (teams_df, games_df, team_regions, enrichment_coverage) from an
    archived ratings.json.

    Durations are imputed from margin, exactly as the normalizer does when
    MaxPreps halftime data is absent; regulation scores equal reported scores
    (no MaxPreps shootout correction is stored in ratings.json).
    """
    from pipeline.normalize import impute_duration_minutes

    data = json.loads(Path(path).read_text())
    teams_rows, team_regions = [], {}
    for t in data["teams"]:
        tid = int(t["team_id"])
        cls = t.get("class") or ""
        region = t.get("region_or_area")
        if region:
            team_regions[tid] = region
        teams_rows.append({
            "team_id": tid,
            "name": t.get("name", str(tid)),
            "class": cls,
            "region_or_area": region,
            "structure_type": "area" if "Area" in (region or "") else "region",
            "is_private": t.get("playoff_bracket") == "Private" or cls == "Private",
            "is_ghsa": tid > 0,
            "maxpreps_url_slug": None,
            "maxpreps_ranking": t.get("maxpreps_state_rank"),
            "psr_rank": t.get("psr_rank"),
        })

    rows: dict[tuple, dict] = {}
    for t in data["teams"]:
        tid = int(t["team_id"])
        for s in t.get("schedule", []):
            if s.get("playoff_round"):
                continue  # came from playoff_games.csv; loaded separately
            opp = int(s["opponent_id"])
            key = (s["date"], min(tid, opp), max(tid, opp))
            if key in rows:
                continue
            if s["home_away"] == "A":
                h, a, hg, ag = opp, tid, s["goals_against"], s["goals_for"]
            else:
                h, a, hg, ag = tid, opp, s["goals_for"], s["goals_against"]
            non_ghsa = h < 0 or a < 0
            rows[key] = {
                "date": s["date"],
                "home_team_id": h,
                "away_team_id": a,
                "home_goals": hg,
                "away_goals": ag,
                "home_goals_regulation": hg,
                "away_goals_regulation": ag,
                "neutral_site": s["home_away"] == "N",
                "is_non_ghsa": non_ghsa,
                "non_ghsa_opponent_name": s.get("opponent_name") if non_ghsa else None,
                "duration_used_min": impute_duration_minutes(abs(hg - ag)),
                "observed_duration_min": None,
                "maxpreps_matched": False,
                "score_discrepancy": False,
            }
    games = pd.DataFrame(list(rows.values()))
    games["date"] = pd.to_datetime(games["date"])
    games = games.sort_values("date", kind="stable").reset_index(drop=True)
    return pd.DataFrame(teams_rows), games, team_regions, data.get("enrichment_coverage", {})


def load_season_games(season_dir: str | Path,
                      include_playoffs: bool = True) -> tuple[pd.DataFrame, dict[int, str]]:
    """
    All known games for an archived season: regular season from ratings.json
    (if archived) plus state playoffs from playoff_games.csv (if ingested).
    Returns (games_df, team_id -> class); class comes from that season's
    ratings.json when present.
    """
    from pipeline.playoff_history import load_playoff_games, merge_with_regular_season

    season_dir = Path(season_dir)
    regular, team_class = pd.DataFrame(), {}
    if (season_dir / "ratings.json").exists():
        teams, regular, _, _ = load_season_ratings(season_dir / "ratings.json")
        team_class = {int(r.team_id): r["class"] for _, r in teams.iterrows()}
    playoffs = load_playoff_games(season_dir) if include_playoffs else pd.DataFrame()
    games = merge_with_regular_season(regular, playoffs)
    if games.empty:
        raise FileNotFoundError(f"no games archived under {season_dir}")
    return games, team_class
