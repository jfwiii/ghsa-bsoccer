"""
Download and resolve past GHSA boys state-playoff brackets.

Usage:
  python scripts/ingest_playoff_history.py                 # 2022-23 .. 2025-26
  python scripts/ingest_playoff_history.py 2024-25 --refresh

Writes seasons/<label>/playoff_brackets/<class>.txt (raw exports) and
seasons/<label>/playoff_games.csv (games with resolved team ids). Names are
resolved against the newest archived season's team list.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import archive, playoff_history as ph  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("playoff-history")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seasons", nargs="*", default=["2022-23", "2023-24", "2024-25", "2025-26"])
    ap.add_argument("--refresh", action="store_true", help="re-download exports already saved")
    ap.add_argument("--teams-from", default=None,
                    help="ratings.json whose team list names resolve against (default: newest archived)")
    args = ap.parse_args()

    teams_src = Path(args.teams_from) if args.teams_from else max(
        archive.SEASONS_DIR.glob("*/ratings.json"))
    teams, _, _, _ = archive.load_season_ratings(teams_src)
    log.info("resolving names against %s (%d teams)", teams_src, len(teams))

    for label in args.seasons:
        ph.fetch_exports(label, refresh=args.refresh)
        games = ph.build_playoff_games(label, teams)
        if games.empty:
            log.warning("%s: no playoff games parsed", label)
            continue
        unresolved = games[games["home_team_id"].isna() | games["away_team_id"].isna()]
        names = sorted({r.home_name_raw for r in unresolved.itertuples() if str(r.home_match).startswith("unresolved")}
                       | {r.away_name_raw for r in unresolved.itertuples() if str(r.away_match).startswith("unresolved")})
        path = ph.save_playoff_games(games, label)
        log.info("%s: %d games (%d shootouts) → %s; %d dropped, unresolved names: %s",
                 label, len(games), int(games["went_to_shootout"].sum()), path,
                 len(unresolved), ", ".join(names) or "none")


if __name__ == "__main__":
    main()
