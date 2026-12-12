"""
Check model.psr digit for digit against a GHSA PSR table.

Downloads GHSA's PSR table for a sport and that season's schedule CSV,
computes PSR from every final game up to the table's "Updated" date, and
reports how many teams match GHSA's WP, OWP, OOWP and PSR to 5 decimals.

  python scripts/check_psr_ghsa.py                       # 2026 football (final)
  python scripts/check_psr_ghsa.py --sport soccer --code M-SC --season 2026-2027

Result on 2026 football (Dec 2026): WP, OWP and OOWP match GHSA to all 5
decimals for all 401 ranked teams, PSR to within 0.00001 (GHSA's last PSR
digit isn't reproducible even from its own published WP/OWP/OOWP).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import requests  # noqa: E402

from model import psr  # noqa: E402

BASE = "https://www.ghsa.net"
UA = {"User-Agent": "GHSABSoccerRatings/0.1 (research ratings)"}


def _text(page: str) -> str:
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))


def published(sport: str) -> tuple[dict[str, tuple[float, ...]], dt.date | None]:
    page = requests.get(f"{BASE}/schedule-ranking-view/{sport}", headers=UA, timeout=60).text
    t = _text(page)
    m = re.search(r"Updated: (\d\d/\d\d/\d{4})", t)
    updated = dt.datetime.strptime(m.group(1), "%m/%d/%Y").date() if m else None
    t = t[t.find("Export Rankings"):]
    vals: dict[str, tuple[float, ...]] = {}
    for r in re.finditer(r"\d+ (.+?) \d+ - \d+(?: - \d+)? ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) explain", t):
        vals.setdefault(r.group(1).replace(" (Private)", ""), tuple(float(x) for x in r.group(2, 3, 4, 5)))
    return vals, updated


def schedule_games(code: str, season: str, through: dt.date | None):
    page = requests.get(f"{BASE}/schedule-view/{code}.{season}/schedule", headers=UA, timeout=60).text
    m = re.search(r'href="([^"]+\.csv)"', page)
    if not m:
        raise SystemExit(f"no schedule CSV on {code}.{season}")
    url = m.group(1) if m.group(1).startswith("http") else BASE + m.group(1)
    rows = list(csv.DictReader(io.StringIO(requests.get(url, headers=UA, timeout=60).text),
                               skipinitialspace=True))
    schools = {r["School"].strip() for r in rows}
    games, every = {}, {}
    for r in rows:
        d = dt.datetime.strptime(r["Date/Time"].split()[0], "%m/%d/%Y").date()
        h, a = r["Home"].strip(), r["Visitor"].strip()
        every[(d, h, a)] = (h, a)
        if r.get("Final", "").strip() != "Y" or (through and d > through):
            continue
        games[(d, h, a)] = (h, a, int(r["Home Score"]), int(r["Vistor Score"]))
    # the non-GHSA cap is on the full schedule (posted games, played or not)
    scheduled = psr.scheduled_contests(list(every.values()))
    return sorted(schools), list(games.values()), scheduled


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sport", default="football", help="GHSA's slug, e.g. football, soccer")
    ap.add_argument("--code", default="M-FB", help="schedule code, e.g. M-FB, M-SC")
    ap.add_argument("--season", default="2026-2027")
    args = ap.parse_args(argv)

    vals, updated = published(args.sport)
    if not vals:
        raise SystemExit(f"no PSR table for {args.sport}")
    schools, games, scheduled = schedule_games(args.code, args.season, updated)
    print(f"{len(vals)} ranked teams, {len(games)} final games through {updated}")
    # GHSA doesn't cap the non-GHSA wins of teams it doesn't rank ("NR" on the
    # explain pages: e.g. 2026 football's Baconton, 4 of 10 counted at 0.9).
    scheduled.update({n: 10 ** 6 for n in schools if n not in vals})
    ours = psr.psr_table(schools, games, scheduled=scheduled)
    missing = [n for n in vals if n not in ours]
    if missing:
        print("not in the schedule:", missing)
    keys = ["wp", "owp", "oowp", "psr"]
    diffs = {k: [] for k in keys}
    worst = []
    for n, v in vals.items():
        if n not in ours:
            continue
        for k, x in zip(keys, v):
            diffs[k].append(abs(round(ours[n][k] + 1e-12, 5) - x))
        worst.append((abs(round(ours[n]["psr"] + 1e-12, 5) - v[3]), n, v,
                      tuple(round(ours[n][k], 5) for k in keys)))
    for k in keys:
        d = np.array(diffs[k])
        print(f"{k:5s} exact {int((d < 5e-6).sum())}/{len(d)}, within 0.00001 {int((d < 1.5e-5).sum())}, "
              f"max diff {d.max():.5f}")
    print("largest PSR differences (GHSA wp/owp/oowp/psr vs ours):")
    for w in sorted(worst, reverse=True)[:8]:
        if w[0] >= 1.5e-5:
            print(f"  {w[1]}: {w[2]} vs {w[3]}")


if __name__ == "__main__":
    main()
