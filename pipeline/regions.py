"""
Region alignments: repair the scraped map and resolve schools to team ids.

GHSA's alignment page lists every class, each region under a heading such
as "7-AA (9)" and then its schools. The scraper recognises the AAAAAA … AA
headings but not the Class A ones ("A Division I (77)", "1-A Division I (7)",
…), so every A DI and A DII school, plus the page's footer lines, came back
labelled with the last heading it did recognise, 8-AA. `repair_region_map`
walks the entries in page order and re-labels them.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

# "1-A Division I (7)" → region 1 of A DI;  "A Division II (79)" → class heading
_REGION_HEAD = re.compile(r"^(\d+)-A Division (I{1,2}) \(\d+\)$")
_CLASS_HEAD = re.compile(r"^A Division (I{1,2}) \(\d+\)$")
# Page footer and other non-school lines
_JUNK = re.compile(r"^(\d+ Schools|\*\*.*|NR - .*|.*\(\d+\))$")


def repair_region_map(region_map: dict) -> dict[str, tuple[str, str]]:
    """
    Return {school: (region_label, class)} with Class A regions labelled
    "N-A DI" / "N-A DII" (class "A DI" / "A DII") and heading/footer lines
    removed. Relies on the map keeping page order (the scraper builds it in
    order; JSON round-trips keep it too).
    """
    out: dict[str, tuple[str, str]] = {}
    in_class_a = False                           # past the first Class A heading
    current: Optional[tuple[str, str]] = None    # Class A region now being listed
    for name, val in region_map.items():
        name = name.strip()
        m = _REGION_HEAD.match(name)
        if m:
            div = "DI" if m.group(2) == "I" else "DII"
            in_class_a, current = True, (f"{m.group(1)}-A {div}", f"A {div}")
        elif _CLASS_HEAD.match(name) or _JUNK.match(name):
            in_class_a, current = in_class_a or bool(_CLASS_HEAD.match(name)), None
        elif in_class_a:
            if current is not None:          # schools outside any region are dropped
                out[name] = current
        else:
            out[name] = (val[0], val[1])
    return out


def resolve_region_alignments(region_map: dict, teams: pd.DataFrame) -> dict[int, str]:
    """
    Map alignment school names to team ids → region label.

    Uses the playoff ingest's whole-name resolver (exact, unique word-prefix,
    or near-identical spelling) rather than a partial-string fuzzy score, which
    mapped e.g. the Class A school "Savannah" onto Savannah Arts Academy.
    Each team gets at most one region; a school whose class doesn't match the
    team's is skipped (a team listed as "Private" may sit in any class's region).
    """
    from pipeline.playoff_history import NameResolver

    fixed = repair_region_map(region_map)
    resolver = NameResolver(teams)
    team_class = {int(r.team_id): r["class"] for _, r in teams.iterrows()} if "class" in teams else {}
    out: dict[int, str] = {}
    unresolved, clash = [], []
    for school, (label, cls) in fixed.items():
        tid, _, _ = resolver.resolve(school)
        if tid is None:
            unresolved.append(school)
            continue
        tcls = team_class.get(tid) or ""
        if tcls not in ("", "Private") and cls and tcls != cls:
            clash.append(f"{school} ({cls} vs {team_class[tid]})")
            continue
        if tid in out and out[tid] != label:
            clash.append(f"{school} (also {out[tid]})")
            continue
        out[tid] = label
    log.info("region alignment: %d schools → %d teams; %d not in the team list, %d skipped",
             len(fixed), len(out), len(unresolved), len(clash))
    if clash:
        log.info("region alignment skipped: %s", "; ".join(clash))
    return out


def save_region_map(region_map: dict, season_dir: Path) -> Path:
    season_dir.mkdir(parents=True, exist_ok=True)
    path = season_dir / "region_alignments.json"
    path.write_text(json.dumps(region_map, indent=1))
    return path


# ---------------------------------------------------------------------------
# GHSA's own alignment page (/<season>-region-alignments), 2026-27 on
# ---------------------------------------------------------------------------

_PAGE_REGION = re.compile(r"^(\d+)-(A+)\s*\(\d+\)$")
_PAGE_CLASS = re.compile(r"^(A+)\s*\(\d+\)$")
_PAGE_END = re.compile(r"^\d+ Schools$")


def parse_alignment_page(page_html: str) -> dict[str, tuple[str, str]]:
    """
    {school: (region_label, class)} from GHSA's region-alignment page, in page
    order, e.g. "Camden County": ("1-AAAAAAA", "AAAAAAA"), "Pelham": ("1-A", "A").
    The "**" (no varsity football) and "NR" markers are dropped. These are the
    football regions; Class A soccer is an area sport and may differ.
    """
    import html as html_mod
    body = re.sub(r"<script.*?</script>|<style.*?</style>", "", page_html, flags=re.S)
    lines = [re.sub(r"\s+", " ", html_mod.unescape(x)).strip()
             for x in re.sub(r"<[^>]+>", "\n", body).split("\n")]
    lines = [x for x in lines if x]
    try:
        start = next(i for i, x in enumerate(lines) if re.search(r"Region Alignments$", x)
                     and i + 1 < len(lines) and _PAGE_CLASS.match(lines[i + 1]))
    except StopIteration:
        return {}
    out: dict[str, tuple[str, str]] = {}
    current: Optional[tuple[str, str]] = None
    for x in lines[start + 1:]:
        if _PAGE_END.match(x):
            break
        m = _PAGE_REGION.match(x)
        if m:
            current = (f"{m.group(1)}-{m.group(2)}", m.group(2))
            continue
        if _PAGE_CLASS.match(x):
            current = None
            continue
        if current is not None:
            name = re.sub(r"\s+(\*\*|NR)$", "", x).strip()
            out[name] = current
    return out


def fetch_alignment_page(label: str, session=None) -> Optional[dict[str, tuple[str, str]]]:
    """GHSA's alignment for a season ('2026-27'), or None if not published."""
    import requests
    from pipeline.playoff_history import BASE_URL, USER_AGENT, season_long
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", USER_AGENT)
    url = f"{BASE_URL}/{season_long(label)}-region-alignments"
    try:
        page = session.get(url, timeout=30)
        page.raise_for_status()
    except requests.RequestException as e:
        log.info("alignment page %s unavailable: %s", url, e)
        return None
    parsed = parse_alignment_page(page.text)
    return parsed or None


# ---------------------------------------------------------------------------
# Class A soccer areas (/soccer-areas-<cycle>), 2026-28 on
# ---------------------------------------------------------------------------
# Class A is an "area" sport in soccer: its areas are posted separately and
# differ from the football regions on the alignment page.

_AREA = re.compile(r"^Area (\d+)-(A)\s*\(\d+\)$")
_AREA_STOP = re.compile(r"^=+$|^Area Coordinator$")


def area_cycle(label: str) -> str:
    """'2026-27' and '2027-28' → '2026-2028' (GHSA realigns every two years, even years)."""
    start = int(label[:4])
    start -= start % 2
    return f"{start}-{start + 2}"


def parse_area_page(page_html: str) -> dict[str, tuple[str, str]]:
    """{school: ("3-A", "A")} from GHSA's soccer-areas page."""
    import html as html_mod
    body = re.sub(r"<script.*?</script>|<style.*?</style>", "", page_html, flags=re.S)
    lines = [re.sub(r"\s+", " ", html_mod.unescape(x)).strip()
             for x in re.sub(r"<[^>]+>", "\n", body).split("\n")]
    out: dict[str, tuple[str, str]] = {}
    current = None
    for x in (x for x in lines if x):
        if _PAGE_END.match(x):
            break
        m = _AREA.match(x)
        if m:
            current = (f"{m.group(1)}-A", "A")
            continue
        if _AREA_STOP.match(x) or _PAGE_CLASS.match(x):
            current = None
            continue
        if current is not None:
            out[x] = current
    return out


def fetch_area_page(label: str, session=None) -> Optional[dict[str, tuple[str, str]]]:
    """Class A soccer areas for a season's cycle, or None if not published."""
    import requests
    from pipeline.playoff_history import BASE_URL, USER_AGENT
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", USER_AGENT)
    url = f"{BASE_URL}/soccer-areas-{area_cycle(label)}"
    try:
        page = session.get(url, timeout=30)
        page.raise_for_status()
    except requests.RequestException as e:
        log.info("soccer areas page %s unavailable: %s", url, e)
        return None
    return parse_area_page(page.text) or None


def apply_areas(region_map: dict[str, tuple[str, str]],
                areas: Optional[dict[str, tuple[str, str]]]) -> dict[str, tuple[str, str]]:
    """
    The alignment with Class A's football regions replaced by the soccer
    areas: Class A schools not in an area (no soccer team) lose their region.
    """
    if not areas:
        return region_map
    out = {s: rc for s, rc in region_map.items() if rc[1] != "A"}
    out.update(areas)
    return out


def load_areas(label: str, season_dir: Path, offline: bool = False) -> Optional[dict[str, tuple[str, str]]]:
    """Fetch (unless offline) and save seasons/<label>/soccer_areas.json; else the saved copy."""
    path = season_dir / "soccer_areas.json"
    areas = None if offline else fetch_area_page(label)
    if areas:
        season_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(areas, indent=1))
    elif path.exists():
        areas = {k: tuple(v) for k, v in json.loads(path.read_text()).items()}
    return areas
