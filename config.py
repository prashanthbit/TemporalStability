"""Shared configuration: paths, seeds and the FSLSM activity-type mapping.

Everything downstream imports from here so that no constant is duplicated.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parent
# This repository is self-contained: data lives under ./data, results under ./results.
RAW_DIR = CODE_DIR / "data" / "raw"       # put the unzipped OULAD csv files here (see docs/DATA.md)
PROC_DIR = CODE_DIR / "data" / "processed"
EPM_DIR = CODE_DIR / "data" / "epm" / "EPM Dataset 2"
DOCS_DIR = CODE_DIR / "docs"
PAPER_DIR = CODE_DIR          # kept so existing imports resolve inside this repo
RESULTS_DIR = CODE_DIR / "results"
PROC_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- seeds
SEED = 20260928  # single global seed; model seeds are derived as SEED + fold/run index

# ------------------------------------------------------------------- weekly binning
DAYS_PER_WEEK = 7
# OULAD `date` is days relative to the start of the module presentation.
# week = floor(date / 7) for date >= 0  ->  week 0 = days 0..6.
# date < 0 is pre-course activity and is handled separately (see build_weekly.py).

# --------------------------------------------------------- FSLSM mapping (Nazempour)
# Nazempour & Darabi 2023, Educ. Sci. 13(5):457, Table 2. The published table spells
# three types as "externalquez", "dataPlus", "dualPane"; normalised here to the OULAD
# vocabulary (externalquiz, dataplus, dualpane). The mapping's own cited sources are
# Garcia et al. 2007 and Graf et al. 2009.
FSLSM_MAPPING = {
    "processing": ["forumng", "oucollaborate", "ouwiki", "glossary", "htmlactivity"],
    "perception": ["oucontent", "questionnaire", "quiz", "externalquiz"],
    "input": ["dataplus", "dualpane", "folder", "page", "homepage", "resource",
              "url", "ouelluminate", "subpage"],
    "understanding": ["repeatactivity", "sharedsubpage"],
}

# All 20 activity types present in OULAD's vle.csv.
ACTIVITY_TYPES = sorted(
    {a for types in FSLSM_MAPPING.values() for a in types}
)

# Threshold used throughout the feasibility analysis for "enough weeks for a
# sequence model".
MIN_ACTIVE_WEEKS = 8
