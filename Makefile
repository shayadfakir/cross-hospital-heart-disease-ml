PYTHON ?= .venv/Scripts/python.exe

.PHONY: all download validate test clean

all:
	$(PYTHON) run_all.py

download:
	$(PYTHON) scripts/download_data.py

validate:
	$(PYTHON) scripts/validate_data.py

test:
	$(PYTHON) -m pytest -v

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['results/tables','results/figures','results/predictions','results/models','results/logs']]"
