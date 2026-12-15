# DriftOff — run commands. `make` (or `make help`) lists the targets.
# Works on Windows (cmd or Git Bash) and macOS/Linux: recipes avoid shell-specific syntax.

ifeq ($(OS),Windows_NT)
    PY := .venv/Scripts/python.exe
    SYS_PY := python
else
    PY := .venv/bin/python
    SYS_PY := python3
endif

STATE ?=

.DEFAULT_GOAL := help
.PHONY: help setup venv install freeze test test-engine test-estimation test-levers test-io test-app \
        demo engine validate levers presets report-figs app checkin clean

help:
	@echo DriftOff make targets:
	@echo   make setup       - create .venv and install everything - venv + install
	@echo   make venv        - create the .venv virtual environment
	@echo   make install     - install requirements.txt and the driftoff package - editable
	@echo   make freeze      - regenerate requirements.txt from the venv
	@echo   make test        - run the whole pytest suite
	@echo   make test-engine / test-estimation / test-levers / test-io / test-app - one test file
	@echo   make demo        - Phase 1: verify Perron-Frobenius on the demo chain - scripts/pf_demo.py
	@echo   make engine      - Phase 2: print every engine quantity for the demo chain - scripts/engine_demo.py
	@echo   make validate    - Phase 3: estimator error vs amount of data - scripts/validate_estimator.py
	@echo   make levers      - Phase 4: rank habit tweaks, first-order vs exact - scripts/lever_demo.py
	@echo   make presets     - Phase 5: regenerate the demo profiles in data/presets/
	@echo   make report-figs - demo + validate + levers: every figure in docs/figs/ used by docs/REPORT.md
	@echo   make app         - Phase 6: launch the Streamlit UI - app/main.py
	@echo   make checkin STATE=Rest - log an activity to data/my_log.csv, quote names with spaces
	@echo   make clean       - remove caches, build metadata and generated figures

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

test-engine:
	$(PY) -m pytest tests/test_markov.py -v

test-estimation:
	$(PY) -m pytest tests/test_synthetic.py tests/test_estimation.py -v

test-levers:
	$(PY) -m pytest tests/test_levers.py -v

test-io:
	$(PY) -m pytest tests/test_io.py -v

test-app:
	$(PY) -m pytest tests/test_app.py -v

demo:
	$(PY) scripts/pf_demo.py

engine:
	$(PY) scripts/engine_demo.py

validate:
	$(PY) scripts/validate_estimator.py

levers:
	$(PY) scripts/lever_demo.py

presets:
	$(PY) scripts/make_presets.py

report-figs: demo validate levers

app:
	$(PY) -m streamlit run app/main.py

checkin:
	$(PY) scripts/checkin.py "$(STATE)"

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [*pathlib.Path('.').rglob('__pycache__'), *pathlib.Path('.').glob('*.egg-info'), pathlib.Path('.pytest_cache')] if '.venv' not in p.parts]; [f.unlink() for f in pathlib.Path('docs/figs').glob('*.png')]"
