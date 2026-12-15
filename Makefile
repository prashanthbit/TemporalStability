.PHONY: help verify test install pipeline epm revision1 all numbers clean

help:
	@echo "make install   install the pinned dependencies"
	@echo "make verify    check the paper's numbers against results/ (no data needed)"
	@echo "make test      run the lsaudit unit tests (no data needed)"
	@echo "make pipeline  full reproduction from the raw data (about 4 hours)"
	@echo "make epm       EPM replication (Supplement S2; needs the UCI EPM data)"
	@echo "make revision1 revision-1 analyses and the corrected re-run (about 6 hours)"
	@echo "make all       pipeline + epm + revision1: every number of the revised paper"
	@echo "make numbers   rebuild results/paper_numbers.json from results/"

install:
	pip install -r requirements.txt

verify:
	python verify.py

test:
	python -m pytest lsaudit/tests -q

pipeline:
	python build_weekly.py && python feasibility.py && python label_design.py
	python dataset.py
	./run_parallel.sh && ./run_all_temporal.sh && ./run_strict.sh && ./run_sensing_canonical.sh
	./finalise.sh
	python run_shap.py && python run_outcomes.py && python figures.py
	$(MAKE) numbers

revision1:
	python revision1/a_stability_adjusted.py
	python revision1/c_transparent_baselines.py
	python revision1/b_design_ladder.py && python revision1/b_design_ladder.py --summarise
	python revision1/d_outcomes_decision_point.py 1 && python revision1/d_outcomes_decision_point.py 2
	python revision1/d_rq4_fit.py
	python revision1/e_leave_module_out.py
	PY=python ./revision1/canon_run_all.sh
	python revision1/canon_analyse.py
	python revision1/canon_primary_tests.py
	python revision1/canon_robust_tables.py
	python revision1/canon_figures.py
	python revision1/canon_build_doc.py
	python revision1/make_report.py
	python revision1/tex_tables.py
	python revision1/tex_tables_canon.py

epm:
	python epm_build.py && python epm_indices.py && python epm_forecast.py && python epm_report.py

all: pipeline epm revision1

numbers:
	python make_paper_numbers.py

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
