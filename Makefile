PYTHON ?= python

.PHONY: run test
run:
	$(PYTHON) -m src.cli benchmark

test:
	$(PYTHON) -m pytest -q
