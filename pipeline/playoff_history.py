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
# Bracket keys → URL slug. GHSA reclassified for 2026-28: a 7A class was
# added and Class A (no longer split into Division I / II) became an area sport.
CLASS_SLUGS_2026 = {
    "AAAAAAA": "class-aaaaaaa",
    "AAAAAA": "class-aaaaaa",
    "AAAAA": "class-aaaaa",
    "AAAA": "class-aaaa",
    "AAA": "class-aaa",
    "AA": "class-aa",
    "A": "class-a",
    "Private": "private",
}

CLASS_SLUGS = {   # through 2025-26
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


def class_slugs(label: str) -> dict[str, str]:
    """Bracket keys and URL slugs for a season ('2026-27' → the 7A-era classes)."""
    return dict(CLASS_SLUGS_2026 if int(label[:4]) >= 2026 else CLASS_SLUGS)


_SLUG_KEYS = {v: k for k, v in {**CLASS_SLUGS, **CLASS_SLUGS_2026}.items()}


def discover_class_slugs(label: str, session: Optional[requests.Session] = None) -> Optional[dict[str, str]]:
    """
    Read the season's boys-soccer bracket pages off GHSA's
    "/<season>-championship-brackets" listing (only the current season has
    one). None if the page or its soccer links aren't there.
    """
    session = session or _session()
    url = f"{BASE_URL}/{season_long(label)}-championship-brackets"
    try:
        page = session.get(url, timeout=30)
        page.raise_for_status()
    except requests.RequestException as e:
        log.info("bracket listing %s unavailable: %s", url, e)
        return None
    pat = re.compile(rf"{re.escape(season_long(label))}-ghsa-([a-z-]+?)-boys-state-soccer-championship-bracket")
    slugs = sorted(set(pat.findall(page.text)))
    if not slugs:
        return None
    out = {}
    for slug in slugs:
        key = _SLUG_KEYS.get(slug)
        if key is None:
            log.warning("unknown boys-soccer bracket slug %r on %s", slug, url)
            continue
        out[key] = slug
    order = list(CLASS_SLUGS_2026) + [k for k in CLASS_SLUGS if k not in CLASS_SLUGS_2026]
    return {k: out[k] for k in order if k in out}


def season_class_slugs(label: str, discover: bool = False) -> dict[str, str]:
    """class_slugs(label), replaced by GHSA's own listing when `discover` finds one."""
    found = discover_class_slugs(label) if discover else None
    if found and found != class_slugs(label):
        log.info("bracket classes for %s from GHSA's listing: %s", label, ", ".join(found))
    return found or class_slugs(label)


def bracket_path(label: str, key: str, slugs: Optional[dict[str, str]] = None) -> str:
    slug = (slugs or class_slugs(label))[key]
    return f"/{season_long(label)}-ghsa-{slug}-boys-state-soccer-championship-bracket"


def bracket_url(label: str, key: str, slugs: Optional[dict[str, str]] = None) -> str:
    return BASE_URL + bracket_path(label, key, slugs)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

def fetch_exports(label: str, seasons_dir: Path = Path("seasons"),
                  session: Optional[requests.Session] = None,
                  delay: float = 1.5, refresh: bool = False,
                  slugs: Optional[dict[str, str]] = None) -> dict[str, Path]:
    """Download each class's bracket export for a season (skips files already saved)."""
    out_dir = seasons_dir / label / "playoff_brackets"
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or _session()
    slugs = slugs or class_slugs(label)
    saved: dict[str, Path] = {}
    for key in slugs:
        dest = out_dir / f"{key.replace(' ', '_')}.txt"
        if dest.exists() and not refresh:
            saved[key] = dest
            continue
        url = bracket_url(label, key, slugs)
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

def parse_rounds(text: str) -> list[list[dict]]:
    """
    Parse one export into rounds of bracket slots, in bracket order.

    Every line in a round is a slot: a played game ("A: 2, B: 1"), a game not
    yet played or not reported ("A, B"), or a bye ("A, "). Each slot is a dict
    with a_name, a_goals, a_pk, b_name, b_goals, b_pk (goals None when
    unplayed; b_name "" for a bye).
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
        sides = []
        for part in parts:
            part = html.unescape(part).strip()
            hit = _SIDE_RE.match(part)
            if hit:
                sides.append((hit["name"].strip(), int(hit["goals"]),
                              int(hit["pk"]) if hit["pk"] else None))
            else:
                sides.append((part, None, None))
        (an, ag, ap), (bn, bg, bp) = sides
        if not an:
            continue
        rounds[-1].append({"a_name": an, "a_goals": ag, "a_pk": ap,
                           "b_name": bn, "b_goals": bg, "b_pk": bp})
    while rounds and not rounds[-1]:
        rounds.pop()
    return rounds


def parse_results(text: str) -> list[dict]:
    """
    Played games of one export, in bracket order (byes and unplayed slots
    dropped). Dicts carry round_index (0 = first round), rounds_total, and
    a/b name, goals, pk.
    """
    rounds = [[g for g in rnd if g["a_goals"] is not None and g["b_goals"] is not None]
              for rnd in parse_rounds(text)]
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
    for key in class_slugs(label):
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


# ---------------------------------------------------------------------------
# Live / archived brackets.json: attach results
# ---------------------------------------------------------------------------

def annotate_bracket_results(brackets: list[dict], teams_df: pd.DataFrame,
                             playoff_games: Optional[pd.DataFrame] = None) -> list[dict]:
    """
    Attach played results to brackets.json matchups, in place.

    Once games are played, GHSA's export lists each result as
    "Team: goals(pk)" with the winner first, and the bracket ingest stores
    that whole string as the raw name. Two things go wrong there: the score is
    never surfaced, and a quoted second team ("Meadowcreek: 4,
    "Heritage,Con: 1"") is cut to '"Heritage', so its id is missing or
    guessed. This
      1. matches each matchup to a parsed result (build_playoff_games) in the
         same bracket and round — by identical raw name first, team id second
         (a team plays once per round) — and takes both teams and the score
         from it;
      2. otherwise splits the score off the raw strings and resolves a
         missing id.
    Sets *_goals / *_pk (regulation + OT goals, shootout goals), cleans
    *_name_raw, and adds played / winner_team_id.
    """
    resolver = NameResolver(teams_df)
    parsed: dict[tuple[str, int], list[dict]] = {}
    if playoff_games is not None and not playoff_games.empty:
        for r in playoff_games.to_dict("records"):
            parsed.setdefault((r["bracket"], int(r["round_index"])), []).append(r)

    def _int(v):
        return None if v is None or (isinstance(v, float) and v != v) else int(v)

    for br in brackets:
        for rnd in br.get("rounds", []):
            pool = parsed.get((br.get("bracket"), int(rnd.get("round", 0)) - 1), [])
            for m in rnd.get("matchups", []):
                m["top_goals"] = m["top_pk"] = m["bottom_goals"] = m["bottom_pk"] = None
                # Raw strings first: clean names, scores, missing ids.
                for side, raw_key, id_key in (("top", "top_name_raw", "top_team_id"),
                                              ("bottom", "bot_name_raw", "bottom_team_id")):
                    raw = m.get(raw_key)
                    if not raw or raw.strip().upper() == "BYE":
                        continue
                    hit = _SIDE_RE.match(raw.strip())
                    if hit:
                        m[raw_key] = hit["name"].strip()
                        m[f"{side}_goals"] = int(hit["goals"])
                        m[f"{side}_pk"] = int(hit["pk"]) if hit["pk"] else None
                    else:
                        m[raw_key] = html.unescape(raw).strip().strip('"')
                    if m.get(id_key) is None:
                        tid, _, _ = resolver.resolve(m[raw_key])
                        m[id_key] = tid
                # Parsed result for this game, if any, wins. Both come from the
                # same export text, so raw names agree exactly (the ingest's
                # ids may be wrong guesses); ids only break ties.
                ids = {m.get("top_team_id"), m.get("bottom_team_id")} - {None}
                names = {m.get("top_name_raw"), m.get("bot_name_raw")} - {None}
                match, best = None, 0
                for r in pool:
                    pair = {_int(r["home_team_id"]), _int(r["away_team_id"])} - {None}
                    score = 2 * len({r["home_name_raw"], r["away_name_raw"]} & names) + len(pair & ids)
                    if score > best:
                        match, best = r, score
                if match is not None:
                    m["top_team_id"], m["bottom_team_id"] = _int(match["home_team_id"]), _int(match["away_team_id"])
                    m["top_name_raw"], m["bot_name_raw"] = match["home_name_raw"], match["away_name_raw"]
                    m["top_goals"], m["bottom_goals"] = (int(match["home_goals_regulation"]),
                                                         int(match["away_goals_regulation"]))
                    m["top_pk"], m["bottom_pk"] = _int(match.get("home_pk")), _int(match.get("away_pk"))
        _set_winners(br.get("rounds", []))
    return brackets


# ---------------------------------------------------------------------------
# brackets.json built from the export
# ---------------------------------------------------------------------------

_ROUND_NAMES = {64: "Round of 64", 32: "Round of 32", 16: "Round of 16",
                8: "Quarterfinals", 4: "Semifinals", 2: "Final"}


def bracket_from_export(text: str, key: str, resolver: NameResolver) -> Optional[dict]:
    """
    Build one brackets.json entry straight from a GHSA export.

    The export lists every slot in bracket order — byes included — so slot i
    of round r feeds game i // 2 of round r + 1. Returns None when the export
    doesn't fit a clean single-elimination shape (first round not a power of
    two, or a later round with an unexpected number of slots), so the caller
    can fall back to the scraped bracket.
    """
    rounds = parse_rounds(text)
    if not rounds:
        return None
    n_r1 = len(rounds[0])
    if n_r1 < 1 or n_r1 & (n_r1 - 1):
        return None
    n_rounds = n_r1.bit_length()          # 16 → 5 rounds (R32 … Final)
    for i, rnd in enumerate(rounds[1:], start=1):
        if len(rnd) not in (0, n_r1 >> i):
            return None
    if len(rounds) > n_rounds:
        return None

    out_rounds, game_no = [], 0
    first_game_of_round = []
    for i in range(n_rounds):
        n_slots = n_r1 >> i
        first_game_of_round.append(game_no + 1)
        src = rounds[i] if i < len(rounds) else []
        matchups = []
        for j in range(n_slots):
            game_no += 1
            m = {"game": game_no, "position": j + 1,
                 "top_team_id": None, "bottom_team_id": None,
                 "top_seed": None, "bottom_seed": None, "host_team_id": None,
                 "top_name_raw": None, "bot_name_raw": None,
                 "top_goals": None, "top_pk": None, "bottom_goals": None, "bottom_pk": None}
            if i > 0:
                m["top_from_game"] = first_game_of_round[i - 1] + 2 * j
                m["bottom_from_game"] = first_game_of_round[i - 1] + 2 * j + 1
            if j < len(src):
                g = src[j]
                m["top_name_raw"], m["top_goals"], m["top_pk"] = g["a_name"], g["a_goals"], g["a_pk"]
                m["top_team_id"] = resolver.resolve(g["a_name"])[0]
                if g["b_name"]:
                    m["bot_name_raw"], m["bottom_goals"], m["bottom_pk"] = g["b_name"], g["b_goals"], g["b_pk"]
                    m["bottom_team_id"] = resolver.resolve(g["b_name"])[0]
                elif i == 0:
                    m["bot_name_raw"] = "BYE"
            if i < n_rounds - 1:
                m["feeds_into"] = None  # filled below
            matchups.append(m)
        out_rounds.append({"round": i + 1, "round_name": _ROUND_NAMES.get(2 * n_slots, f"Round {i + 1}"),
                           "matchups": matchups})
    for i, rnd in enumerate(out_rounds[:-1]):
        for j, m in enumerate(rnd["matchups"]):
            m["feeds_into"] = out_rounds[i + 1]["matchups"][j // 2]["game"]
    _set_winners(out_rounds)
    return {"bracket": key, "rounds": out_rounds, "source": "ghsa-export"}


def _set_winners(rounds: list[dict]) -> None:
    for rnd in rounds:
        for m in rnd["matchups"]:
            tg, bg, tp, bp = m.get("top_goals"), m.get("bottom_goals"), m.get("top_pk"), m.get("bottom_pk")
            m["played"] = tg is not None and bg is not None
            m["winner_team_id"] = None
            if m["played"]:
                shootout = tg == bg and tp is not None and bp is not None
                if tg > bg or (shootout and tp > bp):
                    m["winner_team_id"] = m.get("top_team_id")
                elif bg > tg or (shootout and bp > tp):
                    m["winner_team_id"] = m.get("bottom_team_id")


def brackets_with_results(label: str, teams_df: pd.DataFrame,
                          scraped: Optional[list[dict]] = None,
                          seasons_dir: Path = Path("seasons")) -> list[dict]:
    """
    brackets.json for a season with played results attached.

    Each bracket is built from its saved export when that fits a clean
    bracket shape; otherwise the scraped bracket (pipeline.brackets) is
    annotated with the parsed results instead. Order follows `scraped` when
    given, else the season's classes.
    """
    resolver = NameResolver(teams_df)
    games = load_playoff_games(seasons_dir / label)
    by_key = {b["bracket"]: b for b in (scraped or [])}
    keys = list(by_key) or list(class_slugs(label))
    out = []
    for key in keys:
        path = seasons_dir / label / "playoff_brackets" / f"{key.replace(' ', '_')}.txt"
        built = bracket_from_export(path.read_text(), key, resolver) if path.exists() else None
        if built is not None:
            out.append(built)
        elif key in by_key:
            log.info("bracket %s: export doesn't fit a clean bracket; annotating scraped bracket", key)
            out.extend(annotate_bracket_results([by_key[key]], teams_df, games))
    return out
