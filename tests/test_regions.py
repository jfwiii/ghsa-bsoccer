"""Tests for pipeline/regions.py."""

import pandas as pd

from pipeline import regions

# Page order as the alignment scraper returns it: Class A headings and the
# footer weren't recognised, so they and their schools inherit "8-AA".
RAW = {
    "Rockmart": ["7-AA", "AA"],
    "East Jackson": ["8-AA", "AA"],
    "Hebron Christian": ["8-AA", "AA"],
    "A Division I (77)": ["8-AA", "AA"],
    "1-A Division I (7)": ["8-AA", "AA"],
    "Thomasville": ["8-AA", "AA"],
    "8-A Division I (8)": ["8-AA", "AA"],
    "Athens Academy": ["8-AA", "AA"],
    "A Division II (79)": ["8-AA", "AA"],
    "3-A Division II (12)": ["8-AA", "AA"],
    "Savannah": ["8-AA", "AA"],
    "457 Schools": ["8-AA", "AA"],
    "** - Schools Not Playing Varsity Football (45)": ["8-AA", "AA"],
    "NR - Schools Playing a Non-Region Football Schedule (3)": ["8-AA", "AA"],
}


def test_repair_relabels_class_a_and_drops_headings():
    fixed = regions.repair_region_map(RAW)
    assert fixed == {
        "Rockmart": ("7-AA", "AA"),
        "East Jackson": ("8-AA", "AA"),
        "Hebron Christian": ("8-AA", "AA"),
        "Thomasville": ("1-A DI", "A DI"),
        "Athens Academy": ("8-A DI", "A DI"),
        "Savannah": ("3-A DII", "A DII"),
    }


def test_resolve_whole_names_only():
    teams = pd.DataFrame(
        [(1, "Rockmart", "AA"), (2, "East Jackson", "AA"),
         (3, "Hebron Christian (Private)", "AA"), (4, "Thomasville", "A DI"),
         (5, "Savannah Arts Academy", "AA"), (6, "Athens Academy (Private)", "Private")],
        columns=["team_id", "name", "class"])
    out = regions.resolve_region_alignments(RAW, teams)
    # "Savannah" (A DII) no longer lands on Savannah Arts Academy
    assert out == {1: "7-AA", 2: "8-AA", 3: "8-AA", 4: "1-A DI", 6: "8-A DI"}


PAGE = """<html><h1 class="title">2026-2027 Region Alignments</h1>
<div><p><strong>AAAAAAA (52)</strong></p><p><strong>1-AAAAAAA (5)</strong></p>
<p>Camden County</p><p>Lowndes</p>
<p><strong>A (71)</strong></p><p><strong>1-A (15)</strong></p>
<p>Baker County **</p><p>Pelham</p><p><strong>8-A (9)</strong></p><p>Towns County NR</p>
<p>457 Schools</p><p>** - Schools Not Playing Varsity Football (42)</p></div></html>"""


def test_parse_alignment_page():
    assert regions.parse_alignment_page(PAGE) == {
        "Camden County": ("1-AAAAAAA", "AAAAAAA"),
        "Lowndes": ("1-AAAAAAA", "AAAAAAA"),
        "Baker County": ("1-A", "A"),
        "Pelham": ("1-A", "A"),
        "Towns County": ("8-A", "A"),
    }
    assert regions.parse_alignment_page("<html>nothing</html>") == {}


AREA_HTML = """<div>Soccer Areas for 2026-2028</div><p>Soccer</p><h3>A (36)</h3>
<h4>Area 1-A (2)</h4><p>Atkinson County</p><p>Echols County</p>
<p>============================</p><p>Area Coordinator</p><p>Keenan Thomas</p><p>Atkinson County</p>
<h3>A (36)</h3><h4>Area 6-A (2)</h4><p>B.E.S.T Academy</p><p>Trion</p>
<p>============================</p><p>Area Coordinator</p><p>John Cornett</p><p>Trion</p>
<p>36 Schools</p><p>151 South Bethel Street</p>"""


def test_parse_area_page_and_apply():
    from pipeline import regions
    areas = regions.parse_area_page(AREA_HTML)
    assert areas == {"Atkinson County": ("1-A", "A"), "Echols County": ("1-A", "A"),
                     "B.E.S.T Academy": ("6-A", "A"), "Trion": ("6-A", "A")}
    football = {"Atkinson County": ("2-A", "A"), "Pelham": ("1-A", "A"), "Dalton": ("7-AAAAA", "AAAAA")}
    merged = regions.apply_areas(football, areas)
    assert merged["Atkinson County"] == ("1-A", "A")
    assert "Pelham" not in merged                      # Class A school with no soccer area
    assert merged["Dalton"] == ("7-AAAAA", "AAAAA")
    assert regions.area_cycle("2026-27") == regions.area_cycle("2027-28") == "2026-2028"
