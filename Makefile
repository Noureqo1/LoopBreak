# DriftOff — run commands. `make` (or `make help`) lists the targets.
# Works on Windows (cmd or Git Bash) and macOS/Linux: recipes avoid shell-specific syntax.

ifeq ($(OS),Windows_NT)
    PY := .venv/Scripts/python.exe
    SYS_PY := python
else
    PY := .venv/bin/python
    SYS_PY := python3
endif

.DEFAULT_GOAL := help
.PHONY: help setup venv install freeze test demo app clean

help:
	@echo DriftOff make targets:
	@echo   make setup    - create .venv and install everything (venv + install)
	@echo   make venv     - create the .venv virtual environment
	@echo   make install  - install requirements.txt and the driftoff package (editable)
	@echo   make freeze   - regenerate requirements.txt from the venv
	@echo   make test     - run the pytest suite
	@echo   make demo     - Phase 1: verify Perron-Frobenius on the demo chain (scripts/pf_demo.py)
	@echo   make app      - launch the Streamlit UI (app/main.py, Phase 6)
	@echo   make clean    - remove caches, build metadata and generated figures

setup: venv install

venv:
	$(SYS_PY) -m venv .venv

install:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

freeze:
	$(PY) -m pip freeze --exclude-editable > requirements.txt

test:
	$(PY) -m pytest -v

demo:
	$(PY) scripts/pf_demo.py

ifneq ($(wildcard app/main.py),)
app:
	$(PY) -m streamlit run app/main.py
else
app:
	@echo app/main.py does not exist yet - the Streamlit UI is Phase 6 of IMPLEMENTATION_GUIDE.md.
endif

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [*pathlib.Path('.').rglob('__pycache__'), *pathlib.Path('.').glob('*.egg-info'), pathlib.Path('.pytest_cache')] if '.venv' not in p.parts]; [f.unlink() for f in pathlib.Path('docs/figs').glob('*.png')]"
