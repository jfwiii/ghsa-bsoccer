"""
Past-season playoff results from GHSA's bracket exports.

ghsa.net keeps no regular-season boys-soccer archive, but its bracket search
keeps every state playoff bracket (2022-23 onward). Each bracket page links a
plain-text export with every result, e.g.

    Round 1
    Dacula: 6, Douglas Co: 0
    Pebblebrook: 3(4), S Gwinnett: 3(3)      <- 3-3, Pebblebrook won PKs 4-3
    ...
    Finals
    Campbell: 1, Grayson: 0

Limitations (encoded in the games table):
* no dates — each round gets a nominal date (date_approximate=True); only the
  order matters to Pi, and Dixon-Coles time decay barely changes
* no host — the winner is listed first, so venue is unknown; every playoff
  game is treated as neutral
* names are abbreviated — resolved to 2025-26 GHSA team ids by whole-name
  matching after abbreviation expansion (see NameResolver); schools that no
  longer exist stay unresolved and their games are dropped

Raw exports and the resolved games are stored under seasons/<label>/ so the
history is reproducible without the network:
    seasons/<label>/playoff_brackets/<class>.txt
    seasons/<label>/playoff_games.csv
"""

from __future__ import annotations

import csv
import html
import io
import logging
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from rapidfuzz import fuzz, process

from pipeline.brackets import _expand_bracket_name, _extract_node_id
from pipeline.normalize import impute_duration_minutes

log = logging.getLogger(__name__)

BASE_URL = "https://www.ghsa.net"
USER_AGENT = "GHSABSoccerRatings/0.1 (research ratings; respectful-bot)"

# bracket key (= class label used across the repo) -> URL slug
CLASS_SLUGS = {
    "AAAAAA": "class-aaaaaa",
    "AAAAA": "class-aaaaa",
    "AAAA": "class-aaaa",
    "AAA": "class-aaa",
    "AA": "class-aa",
    "A DI": "class-a-division-i",
    "A DII": "class-a-division-ii",
    "Private": "private",
}

# Nominal dates by distance from the final (GHSA boys playoffs: mid-April to
# mid-May). Only ordering is reliable.
_ROUND_DATES_FROM_END = [(5, 9), (5, 2), (4, 28), (4, 24), (4, 21), (4, 18)]

_SIDE_RE = re.compile(r"^(?P<name>.+?):\s*(?P<goals>\d+)\s*(?:\((?P<pk>\d+)\))?\s*$")
_ROUND_RE = re.compile(r"^(round\s+\d+|quarter-?\s?finals?|semi-?\s?finals?|finals?)$", re.I)


def season_long(label: str) -> str:
    """'2024-25' -> '2024-2025'."""
    start = int(label[:4])
    return f"{start}-{start + 1}"


def bracket_url(label: str, key: str) -> str:
    return f"{BASE_URL}/{season_long(label)}-ghsa-{CLASS_SLUGS[key]}-boys-state-soccer-championship-bracket"


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def fetch_exports(label: str, seasons_dir: Path = Path("seasons"),
                  session: Optional[requests.Session] = None,
                  delay: float = 1.5, refresh: bool = False) -> dict[str, Path]:
    """Download each class's bracket export for a season (skips files already saved)."""
    out_dir = seasons_dir / label / "playoff_brackets"
    out_dir.mkdir(parents=True, exist_ok=True)
    if session is None:
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
    saved: dict[str, Path] = {}
    for key in CLASS_SLUGS:
        dest = out_dir / f"{key.replace(' ', '_')}.txt"
        if dest.exists() and not refresh:
            saved[key] = dest
            continue
        url = bracket_url(label, key)
        try:
            time.sleep(delay)
            page = session.get(url, timeout=30)
            page.raise_for_status()
            node = _extract_node_id(page.text)
            if not node:
                log.warning("%s %s: no bracket export link at %s", label, key, url)
                continue
            time.sleep(delay)
            export = session.get(f"{BASE_URL}/node/{node}/bracket-export-csv", timeout=30)
            export.raise_for_status()
            dest.write_text(export.text)
            saved[key] = dest
            log.info("%s %s: saved bracket export (node %s)", label, key, node)
        except requests.RequestException as e:
            log.warning("%s %s: fetch failed: %s", label, key, e)
    return saved


# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------

def parse_results(text: str) -> list[dict]:
    """
    Parse one export into played games, in bracket order.

    Returns dicts with round_index (0 = first round), rounds_total, and for
    sides a/b: name, goals, pk (shootout goals or None).
    """
    rounds: list[list[dict]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _ROUND_RE.match(line):
            rounds.append([])
            continue
        if line.lower() == "results":
            break
        if not rounds:
            continue  # title line
        try:
            parts = next(csv.reader(io.StringIO(line), skipinitialspace=True))
        except Exception:
            continue
        if len(parts) != 2:
            continue
        a, b = _SIDE_RE.match(parts[0].strip()), _SIDE_RE.match(parts[1].strip())
        if not (a and b):
            continue  # unplayed / forfeit / unparseable
        rounds[-1].append({
            "a_name": a["name"].strip(), "a_goals": int(a["goals"]),
            "a_pk": int(a["pk"]) if a["pk"] else None,
            "b_name": b["name"].strip(), "b_goals": int(b["goals"]),
            "b_pk": int(b["pk"]) if b["pk"] else None,
        })
    rounds = [r for r in rounds if r]
    games = []
    for i, rnd in enumerate(rounds):
        for g in rnd:
            games.append({"round_index": i, "rounds_total": len(rounds), **g})
    return games


# ---------------------------------------------------------------------------
# Resolve names → team ids
# ---------------------------------------------------------------------------

def _load_overrides() -> dict[str, int]:
    import json
    p = Path("pipeline/name_overrides.json")
    return json.loads(p.read_text()).get("overrides", {}) if p.exists() else {}


# Abbreviations seen in past brackets, applied after pipeline.brackets' list.
_EXTRA_EXPANSIONS: list[tuple[str, str]] = [
    (r",\s*Dkb\b", ", DeKalb"), (r",\s*Atl\b", ", Atlanta"), (r",\s*Col\b", ", Columbus"),
    (r",\s*Cart\b", ", Cartersville"), (r",\s*Stck\b", ", Stockbridge"),
    (r",\s*Jones\b", ", Jonesboro"), (r",\s*Carr\b", ", Carroll"), (r",\s*Mcn\b", ", Macon"),
    (r",\s*Evans\b", ", Evans"), (r",\s*WR\b", ", Warner Robins"),
    (r"\bCent\b", "Central"), (r"\bInst\b", "Institute"), (r"\bChar\b", "Charter"),
    (r"\bSch\b", "Scholars"), (r"\bLk\b", "Lake"), (r"\bCr\b", "Creek"), (r"\bLnd\b", "Landing"),
    (r"\bClass\b", "Classical"), (r"\bTr$", "Trinity"), (r"-Tomp$", "-Tompkins"),
    (r"^Chatt\b", "Chattahoochee"), (r"^GA\b", "Georgia"),
    (r"^SE\s+", "Southeast "), (r"^SW\s+", "Southwest "), (r"^NE\s+", "Northeast "),
    (r"^NW\s+", "Northwest "), (r"^Mt\.?\s+Vernon\b", "Mount Vernon"),
]


def _norm(name: str) -> str:
    """Lowercase, drop '(Private)', punctuation other than commas, extra spaces."""
    name = re.sub(r"\s*\(private\)\s*$", "", name.lower())
    name = re.sub(r"[.'`’]", "", name)
    name = re.sub(r"\s*,\s*", ", ", name)
    return re.sub(r"\s+", " ", name).strip()


def expand_name(raw: str) -> str:
    name = html.unescape(raw).strip().strip('"').strip()
    name = _expand_bracket_name(name)
    for pat, rep in _EXTRA_EXPANSIONS:
        name = re.sub(pat, rep, name)
    return re.sub(r"\s+", " ", name).strip()


class NameResolver:
    """
    Bracket name → team_id against the 2025-26 team list.

    Whole-name matching only (partial-string fuzzy scores such as WRatio
    happily map "S Paulding" to North Paulding):
      1. manual override (pipeline/name_overrides.json)
      2. exact match after abbreviation expansion and normalisation
      3. a unique team whose name starts with the expanded name + " "
         ("Calvary Day" → "Calvary Day School")
      4. fuzz.ratio >= 92 with a clear runner-up gap
    Otherwise unresolved — schools that closed, left GHSA or changed name.
    Returns (team_id, score, method).
    """

    def __init__(self, teams_df: pd.DataFrame):
        self.by_norm: dict[str, list[int]] = {}
        for _, r in teams_df.iterrows():
            if int(r["team_id"]) <= 0 or not r.get("name"):
                continue
            self.by_norm.setdefault(_norm(r["name"]), []).append(int(r["team_id"]))
        self.names = list(self.by_norm)
        self.overrides = {_norm(k): int(v) for k, v in _load_overrides().items()}

    def resolve(self, raw: str, key: str = "") -> tuple[Optional[int], float, str]:
        n_raw = _norm(html.unescape(raw).strip('"'))
        if n_raw in self.overrides:
            return self.overrides[n_raw], 100.0, "override"
        n = _norm(expand_name(raw))
        for cand in (n_raw, n):
            ids = self.by_norm.get(cand, [])
            if len(ids) == 1:
                return ids[0], 100.0, "exact"
        pref = [c for c in self.names if c.startswith(n + " ")]
        if len(pref) == 1 and len(self.by_norm[pref[0]]) == 1:
            return self.by_norm[pref[0]][0], 95.0, "prefix"
        top = process.extract(n, self.names, scorer=fuzz.ratio, limit=2)
        if top and top[0][1] >= 92 and (len(top) < 2 or top[0][1] - top[1][1] >= 3):
            ids = self.by_norm[top[0][0]]
            if len(ids) == 1:
                return ids[0], float(top[0][1]), "fuzzy"
        return None, float(top[0][1]) if top else 0.0, "unresolved"


# ---------------------------------------------------------------------------
# Build games
# ---------------------------------------------------------------------------

def _round_date(end_year: int, round_index: int, rounds_total: int) -> date:
    from_end = rounds_total - 1 - round_index
    m, d = _ROUND_DATES_FROM_END[min(from_end, len(_ROUND_DATES_FROM_END) - 1)]
    return date(end_year, m, d)


def build_playoff_games(label: str, teams_df: pd.DataFrame,
                        seasons_dir: Path = Path("seasons")) -> pd.DataFrame:
    """Parse a season's saved exports and resolve teams. One row per game."""
    end_year = int(label[:4]) + 1
    resolver = NameResolver(teams_df)
    rows = []
    for key in CLASS_SLUGS:
        path = seasons_dir / label / "playoff_brackets" / f"{key.replace(' ', '_')}.txt"
        if not path.exists():
            continue
        for g in parse_results(path.read_text()):
            a_id, a_sc, a_scope = resolver.resolve(g["a_name"], key)
            b_id, b_sc, b_scope = resolver.resolve(g["b_name"], key)
            shootout = g["a_pk"] is not None and g["b_pk"] is not None
            ag, bg = g["a_goals"], g["b_goals"]
            # GHSA convention elsewhere in the repo: reported score credits the
            # shootout winner with one goal; *_regulation keeps the true score.
            a_rep = ag + (1 if shootout and g["a_pk"] > g["b_pk"] else 0)
            b_rep = bg + (1 if shootout and g["b_pk"] > g["a_pk"] else 0)
            rows.append({
                "season": label,
                "bracket": key,
                "round_index": g["round_index"],
                "rounds_total": g["rounds_total"],
                "date": _round_date(end_year, g["round_index"], g["rounds_total"]),
                "date_approximate": True,
                "home_team_id": a_id,
                "away_team_id": b_id,
                "home_name_raw": g["a_name"],
                "away_name_raw": g["b_name"],
                "home_match": f"{a_scope}:{a_sc:.0f}",
                "away_match": f"{b_scope}:{b_sc:.0f}",
                "home_goals": a_rep,
                "away_goals": b_rep,
                "home_goals_regulation": ag,
                "away_goals_regulation": bg,
                "home_pk": g["a_pk"],
                "away_pk": g["b_pk"],
                "went_to_shootout": shootout,
                "neutral_site": True,
                "is_non_ghsa": False,
                "is_playoff": True,
                "duration_used_min": impute_duration_minutes(abs(ag - bg)),
            })
    return pd.DataFrame(rows)


def save_playoff_games(games: pd.DataFrame, label: str,
                       seasons_dir: Path = Path("seasons")) -> Path:
    path = seasons_dir / label / "playoff_games.csv"
    games.to_csv(path, index=False)
    return path


def load_playoff_games(season_dir: str | Path) -> pd.DataFrame:
    """Load seasons/<label>/playoff_games.csv as a model-ready games table."""
    path = Path(season_dir) / "playoff_games.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df = df.dropna(subset=["home_team_id", "away_team_id"])
    df["home_team_id"] = df["home_team_id"].astype(int)
    df["away_team_id"] = df["away_team_id"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    for c in ("neutral_site", "is_non_ghsa", "is_playoff", "went_to_shootout"):
        df[c] = df[c].astype(bool)
    return df.reset_index(drop=True)


def merge_with_regular_season(regular: pd.DataFrame, playoffs: pd.DataFrame,
                              window_days: int = 7) -> pd.DataFrame:
    """
    Append playoff games to a season's regular-season games, dropping any
    playoff game already present in the schedules: same pair, same score,
    within `window_days` before the first (nominal) playoff date.
    """
    if playoffs.empty:
        return regular
    if regular.empty:
        return playoffs.reset_index(drop=True)
    start = playoffs["date"].min() - pd.Timedelta(days=window_days)
    late = regular[regular["date"] >= start]
    seen = {(frozenset((int(r.home_team_id), int(r.away_team_id))),
             tuple(sorted((int(r.home_goals), int(r.away_goals)))))
            for r in late.itertuples()}
    keep = [
        (frozenset((int(r.home_team_id), int(r.away_team_id))),
         tuple(sorted((int(r.home_goals), int(r.away_goals))))) not in seen
        for r in playoffs.itertuples()
    ]
    dropped = len(keep) - sum(keep)
    if dropped:
        log.info("playoffs: %d game(s) already in regular-season schedules, skipped", dropped)
    out = pd.concat([regular.assign(is_playoff=False), playoffs[keep]], ignore_index=True)
    return out.sort_values("date", kind="stable").reset_index(drop=True)
