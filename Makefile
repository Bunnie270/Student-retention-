# STRIDE targets. On Windows without `make`, use the equivalent: .\make.ps1 <target>
ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python
else
PY := .venv/bin/python
endif

.PHONY: venv install install-optional test app

venv:
	py -3.11 -m venv .venv || python3.11 -m venv .venv

install: venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps

install-optional:
	$(PY) -m pip install -r requirements-optional.txt

test:
	$(PY) -m pytest

app:
	$(PY) -m streamlit run src/stride/app/main.py
