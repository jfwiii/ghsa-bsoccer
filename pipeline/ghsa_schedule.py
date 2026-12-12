"""
GHSA's season schedule for boys soccer: every school's games, posted and
played, with each school's class and region (or area, for Class A).

GHSA publishes it at /schedule-view/M-SC.<season>/schedule with a "Schedule
CSV Download" link; schools enter their schedules in GHSA's system before the
season (late January) and the list fills in from there. Columns:

    Class, Region, Area, School, Home, Visitor, Date/Time, Location,
    Home Score, Vistor Score, Final

Each game appears once per GHSA school that plays in it. Opponents that are
not GHSA schools (out of state, non-members, "TBA") appear only as Home or
Visitor.

The team pages the pipeline scrapes (GHSA's PSR "explain ranking" pages) list
only games already played, so this is where upcoming games come from.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

BASE_URL = "https://www.ghsa.net"
HEADERS = {"User-Agent": "GHSABSoccerRatings/0.1 (research ratings)"}
FILE_NAME = "ghsa_schedule.csv"

# Share of teams that must have this many games posted before a projection
# treats schedules as complete enough to use non-region games (otherwise the
# teams whose schedules happen to be posted would carry games others don't).
FULL_SCHEDULE_GAMES = 10
FULL_SCHEDULE_SHARE = 0.75

CLASS_NAMES = {"A Division I": "A DI", "A Division II": "A DII"}


def schedule_page_url(label: str) -> str:
    """'2026-27' → GHSA's boys-soccer schedule page for 2026-2027."""
    start = int(label[:4])
    return f"{BASE_URL}/schedule-view/M-SC.{start}-{start + 1}/schedule"


def fetch_schedule_csv(label: str, dest_dir: Path,
                       session: Optional[requests.Session] = None) -> Optional[Path]:
    """
    Download the season's schedule CSV to dest_dir/ghsa_schedule.csv.
    Returns the path, or None when GHSA hasn't posted the season (the saved
    copy, if any, is left alone).
    """
    s = session or requests.Session()
    page_url = schedule_page_url(label)
    try:
        page = s.get(page_url, headers=HEADERS, timeout=60)
        if page.status_code != 200:
            log.info("%s schedule page not posted (%s)", label, page.status_code)
            return None
        m = re.search(r'href="([^"]+\.csv)"', page.text)
        if not m or f"{label[:4]}-{int(label[:4]) + 1}" not in page.text:
            log.info("%s schedule page has no CSV yet", label)
            return None
        url = m.group(1) if m.group(1).startswith("http") else BASE_URL + m.group(1)
        resp = s.get(url, headers=HEADERS, timeout=120)
        resp.raise_for_status()
    except requests.RequestException as e:
        log.warning("couldn't fetch the %s schedule: %s", label, e)
        return None
    text = resp.content.decode("utf-8-sig", errors="replace")
    if "Home" not in text.splitlines()[0]:
        log.warning("%s schedule CSV has an unexpected header: %r", label, text[:120])
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / FILE_NAME
    path.write_text(text)
    log.info("saved the %s GHSA schedule (%d rows) → %s", label, text.count("\n") - 1, path)
    return path


def read_rows(path_or_text) -> list[dict]:
    text = path_or_text.read_text() if isinstance(path_or_text, Path) else str(path_or_text)
    rows = []
    for r in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        rows.append({k.strip(): (v or "").strip() for k, v in r.items() if k})
    return rows


def _date(s: str) -> Optional[dt.date]:
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    return dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2))) if m else None


def _int(s: str) -> Optional[int]:
    return int(s) if re.fullmatch(r"\d+", s or "") else None


def non_ghsa_id(name: str) -> int:
    """Stable negative id for an opponent that isn't a GHSA team (as normalize does)."""
    return -(int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 999_999 + 1)


def region_label(row: dict) -> Optional[str]:
    """'7-AAAA' for a region school, '3-A' for a Class A area."""
    cls = CLASS_NAMES.get(row.get("Class", ""), row.get("Class", ""))
    num = row.get("Region") or row.get("Area")
    return f"{num}-{cls}" if num and cls else None


@dataclass
class Schedule:
    games: list[dict]                                # one per game, deduplicated
    school_region: dict[int, str]                    # team_id → '7-AAAA'
    school_class: dict[int, str]
    unresolved_schools: list[str] = field(default_factory=list)

    def remaining(self, played: list[tuple], today: dt.date) -> list[dict]:
        """
        Scheduled games still to come: no final result, dated today or later,
        and not already among `played` (home, away, ...) — a game the scrape
        has as played is matched by pair, so date shifts don't count it twice.
        Past games with no result (cancelled, unreported) are dropped.
        """
        met = Counter(frozenset(g[:2]) for g in played)
        listed = Counter(frozenset((g["home_id"], g["away_id"])) for g in self.games
                         if g["final"] or (g["date"] and g["date"] < today))
        out = []
        for g in sorted(self.games, key=lambda g: g["date"] or dt.date.max):
            if g["final"] or g["date"] is None or g["date"] < today:
                continue
            pair = frozenset((g["home_id"], g["away_id"]))
            # played games the schedule doesn't show as final yet use up a slot
            if met[pair] > listed[pair]:
                met[pair] -= 1
                continue
            out.append(g)
        return out

    def coverage(self, team_ids, played: list[tuple], today: dt.date,
                 min_games: Optional[int] = None) -> float:
        """Share of teams with at least min_games played or still scheduled."""
        min_games = FULL_SCHEDULE_GAMES if min_games is None else min_games
        n = Counter()
        for g in played:
            n[g[0]] += 1; n[g[1]] += 1
        for g in self.remaining(played, today):
            n[g["home_id"]] += 1; n[g["away_id"]] += 1
        ids = list(team_ids)
        return sum(1 for t in ids if n[t] >= min_games) / max(1, len(ids))


def build_schedule(rows: list[dict], resolver) -> Schedule:
    """
    Resolve names (pipeline.playoff_history.NameResolver) and deduplicate the
    per-school rows into games. A GHSA school the resolver doesn't know keeps a
    negative id like any other unknown opponent.
    """
    schools = {r["School"] for r in rows if r.get("School")}
    ids: dict[str, int] = {}
    unresolved = []
    for name in schools | {r.get("Home", "") for r in rows} | {r.get("Visitor", "") for r in rows}:
        if not name or name.upper() == "TBA":
            continue
        tid = resolver.resolve(name)[0]
        if tid is None:
            tid = non_ghsa_id(name)
            if name in schools:
                unresolved.append(name)
        ids[name] = tid
    school_region, school_class = {}, {}
    for r in rows:
        tid = ids.get(r.get("School", ""))
        if tid is not None and tid > 0:
            reg = region_label(r)
            if reg:
                school_region[tid] = reg
            school_class[tid] = CLASS_NAMES.get(r.get("Class", ""), r.get("Class", ""))
    games: dict[tuple, dict] = {}
    for r in rows:
        h, a = ids.get(r.get("Home", "")), ids.get(r.get("Visitor", ""))
        if h is None or a is None or h == a:
            continue
        d = _date(r.get("Date/Time", ""))
        key = (d, h, a)
        hg, ag = _int(r.get("Home Score", "")), _int(r.get("Vistor Score", r.get("Visitor Score", "")))
        final = r.get("Final", "").upper() == "Y" and hg is not None and ag is not None
        g = games.get(key)
        if g is None or (final and not g["final"]):
            games[key] = {"date": d, "home_id": h, "away_id": a,
                          "home": r.get("Home"), "away": r.get("Visitor"),
                          "home_goals": hg, "away_goals": ag, "final": final,
                          "neutral": False}
    if unresolved:
        log.info("schedule: %d GHSA schools not in the team list: %s",
                 len(unresolved), ", ".join(sorted(unresolved)))
    return Schedule(list(games.values()), school_region, school_class, sorted(unresolved))


def load(label: str, season_dir: Path, resolver, offline: bool = False) -> Optional[Schedule]:
    """Fetch (unless offline) and parse the season's schedule; None if not posted."""
    path = None if offline else fetch_schedule_csv(label, season_dir)
    path = path or (season_dir / FILE_NAME if (season_dir / FILE_NAME).exists() else None)
    if path is None:
        return None
    return build_schedule(read_rows(path), resolver)
