"""Second-platform replication, step 1: parse the UCI Educational Process Mining (EPM)
data set into one tidy event table.

Data: Vahdat, Oneto, Anguita, Funk & Rauterberg (2015), "Educational Process Mining
(EPM): A Learning Analytics Data Set", UCI Machine Learning Repository / EC-TEL 2015
(doi 10.1007/978-3-319-24258-3_26). 115 first-year engineering students, University of
Genoa, 6 Deeds laboratory sessions, one CSV per student per session, 13 columns.
Distributed AS-IS, non-commercial; cited per the data set's README.

Unlike OULAD this log has START AND END TIMESTAMPS, so dwell time is computable -- which
is exactly the signal the OULAD analysis says it lacks.

Run:  python epm_build.py
Out:  ../data/processed/epm_events.parquet
      results/epm_build_log.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import EPM_DIR, PROC_DIR, RESULTS_DIR


PROCESSES = EPM_DIR / "Data" / "Processes"
COLS = ["session", "student_id", "exercise", "activity", "start_time", "end_time",
        "idle_time", "mouse_wheel", "mouse_wheel_click", "mouse_click_left",
        "mouse_click_right", "mouse_movement", "keystroke"]


def _family(activity):
    """Collapse the activity vocabulary to its 11 families (the exercise number is
    carried separately in `exercise`)."""
    a = activity.strip()
    low = a.lower()
    if low.startswith("fsm_es"):
        return "FSM_Es"
    if low.startswith("fsm"):
        return "FSM_Related"
    if a.startswith("Study_Es"):
        return "Study_Es"
    if a.startswith("Deeds_Es"):
        return "Deeds_Es"
    if a.startswith("TextEditor_Es"):
        return "TextEditor_Es"
    return a


def main():
    frames = []
    per_file = []
    for s in range(1, 7):
        folder = PROCESSES / f"Session {s}"
        for f in sorted(folder.iterdir()):
            if f.name.startswith("."):
                continue
            d = pd.read_csv(f, header=None, names=COLS, skipinitialspace=True)
            per_file.append(dict(session=s, file=f.name, rows=len(d)))
            frames.append(d)
    ev = pd.concat(frames, ignore_index=True)
    ev["activity"] = ev.activity.astype(str).str.strip()
    ev["exercise"] = ev.exercise.astype(str).str.strip()
    ev["family"] = ev.activity.map(_family)
    ev["ex_num"] = ev.exercise.str.extract(r"Es_(\d+)_(\d+)")[1].astype(float)

    for c in ["start_time", "end_time"]:
        ev[c] = pd.to_datetime(ev[c].astype(str).str.strip(), format="%d.%m.%Y %H:%M:%S",
                               errors="coerce")
    ev["duration_s"] = (ev.end_time - ev.start_time).dt.total_seconds()
    # `idle_time` is documented as milliseconds of idle time inside the event, but it is
    # not consistent with the start/end stamps: it takes values from -2.1e14 to 7.2e9 and
    # exceeds the event's own duration in 23% of events. It is therefore NOT used; dwell
    # time is end_time - start_time only. The inconsistency is quantified in the log.
    ev["idle_s"] = ev.idle_time / 1000.0

    bad_time = int(ev.start_time.isna().sum() + ev.end_time.isna().sum())
    neg = int((ev.duration_s < 0).sum())
    ev = ev[ev.duration_s.notna() & (ev.duration_s >= 0)].reset_index(drop=True)

    ev = ev.sort_values(["student_id", "session", "start_time"]).reset_index(drop=True)
    ev.to_parquet(PROC_DIR / "epm_events.parquet", index=False)

    log = dict(
        source="UCI Educational Process Mining (EPM) Data Set, Vahdat et al. 2015",
        n_files=len(per_file), n_events=int(len(ev)),
        events_dropped_bad_or_negative_duration=bad_time + neg,
        n_students=int(ev.student_id.nunique()), n_sessions=int(ev.session.nunique()),
        files_per_session={int(s): int(sum(p["session"] == s for p in per_file))
                           for s in range(1, 7)},
        student_sessions=int(ev.groupby(["student_id", "session"]).ngroups),
        activity_families={k: int(v) for k, v in
                           ev.family.value_counts().items()},
        duration_seconds=dict(total=float(ev.duration_s.sum()),
                              median=float(ev.duration_s.median()),
                              p95=float(ev.duration_s.quantile(0.95)),
                              max=float(ev.duration_s.max())),
        idle_time_field_discarded=dict(
            reason=("documented as ms of idle time but inconsistent with the timestamps; "
                    "not used anywhere downstream"),
            min=float(ev.idle_time.min()), max=float(ev.idle_time.max()),
            share_negative=float((ev.idle_time < 0).mean()),
            share_exceeding_event_duration=float(((ev.idle_s) > ev.duration_s).mean())),
        date_range=[str(ev.start_time.min()), str(ev.start_time.max())],
    )
    with open(RESULTS_DIR / "epm_build_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
