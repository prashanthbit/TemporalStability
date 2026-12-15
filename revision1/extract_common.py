"""Shared helpers for the revision-1 detail extractions (extract_*.py).

These scripts only READ the existing pipeline outputs (code/results, data/processed) and
write NEW files to code/results/revision1/details/. They never overwrite a file in
code/results or data/processed.

Run every extraction from the code/ folder:
    cd code && .venv/bin/python revision1/extract_<item>.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from config import PROC_DIR, RESULTS_DIR, SEED  # noqa: E402

DETAILS = RESULTS_DIR / "revision1" / "details"
DETAILS.mkdir(parents=True, exist_ok=True)
PRED_DIR = PROC_DIR / "preds"
KEY = ["code_module", "code_presentation", "id_student"]


def out(name):
    """Path for a new output file; refuses to write outside details/."""
    p = DETAILS / name
    assert DETAILS in p.parents
    return p


def dump_json(obj, name):
    with open(out(name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def write_md(text, name):
    out(name).write_text(text.rstrip() + "\n")


def md_table(df, floatfmt=".4f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)
