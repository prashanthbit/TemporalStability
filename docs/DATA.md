# Getting the data

Neither dataset is redistributed in this repository. Both are public. `data/` is
gitignored and is never committed.

**You do not need either dataset to check the paper's numbers** — `python verify.py` works
from the committed `results/` tables alone. The data is needed only to re-run the pipeline
end to end.

## OULAD — the main dataset

Open University Learning Analytics Dataset, Kuzilek, Hlosta & Zdrahal (2017),
[10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171), released under
CC BY 4.0. The dataset page is linked from that article; it is also mirrored on Kaggle.

Unzip the seven CSV files into `data/raw/`:

```
data/raw/
├── studentVle.csv            433 MB   10,655,280 rows
├── vle.csv                              6,364 rows
├── studentInfo.csv                     32,593 rows
├── studentRegistration.csv             32,593 rows
├── studentAssessment.csv              173,912 rows
├── assessments.csv                        206 rows
└── courses.csv                             22 rows
```

Those are the sizes the committed results were produced from. If your row counts differ,
you have a different revision of the dataset and the numbers will not match exactly.

After `python build_weekly.py`, check `results/build_weekly_log.json` against the
committed copy — it records 39,605,099 clicks in total, 37,457,152 of them in-course, and
1,212,577 student-weeks across 22 module presentations.

## EPM — the replication dataset

Educational Process Mining, Vahdat, Oneto, Anguita, Funk & Rauterberg (2015), EC-TEL,
[10.1007/978-3-319-24258-3_26](https://doi.org/10.1007/978-3-319-24258-3_26), from the
UCI Machine Learning Repository ("Educational Process Mining (EPM): A Learning Analytics
Data Set").

115 first-year engineering students at the University of Genoa, six Deeds laboratory
sessions, one CSV per student per session — 520 session logs in all. Unlike OULAD it
carries start and end timestamps, so dwell time is computable; that is why it is used as
the second platform.

Unzip so that the session logs sit at:

```
data/epm/EPM Dataset 2/Data/Processes/Session <n>/...
```

Then `python epm_build.py` writes `results/epm_build_log.json`, which should report
230,317 events.

## What is committed instead

`results/` holds every table, figure and log the paper draws on. `reported_numbers.csv` links
the numbers printed in the revised article to these files, and `paper_numbers.json` holds the
numbers of the submitted version. That is what makes the paper checkable without a download.
