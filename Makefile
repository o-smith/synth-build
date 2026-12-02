PYTHON = poetry run python -B

.PHONY: figures smoke experiments test
figures:
	$(PYTHON) scripts/make_figures.py $(ARGS)

smoke:
	$(PYTHON) scripts/run_experiment.py --profile smoke $(ARGS)

experiments:
	$(PYTHON) scripts/run_experiment.py --profile paper $(ARGS)

test:
	MPLCONFIGDIR=/tmp/mpl-doppelgen $(PYTHON) -m unittest discover -s tests
