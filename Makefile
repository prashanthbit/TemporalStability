.PHONY: help verify test install pipeline numbers clean

help:
	@echo "make install   install the pinned dependencies"
	@echo "make verify    check the paper's numbers against results/ (no data needed)"
	@echo "make test      run the lsaudit unit tests (no data needed)"
	@echo "make pipeline  full reproduction from the raw data (about 4 hours)"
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

numbers:
	python make_paper_numbers.py

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
