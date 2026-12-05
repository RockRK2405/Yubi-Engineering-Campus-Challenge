# One-command entry point:   make run
IMAGE ?= mmagent:1.0.0
PY    ?= python3
REPORTS := $(CURDIR)/reports

.PHONY: run build docker-run local quick test tournament bench simulate install clean help

help:
	@echo "make run         build container (runs test-suite) + full evaluation -> reports/dashboard.html"
	@echo "make local       full evaluation without Docker (needs: make install)"
	@echo "make quick       ~10s smoke evaluation without Docker"
	@echo "make test        unit + property + invariant + adversarial tests"
	@echo "make tournament  head-to-head arena only"
	@echo "make bench       latency / throughput benchmarks"
	@echo "make simulate SCENARIO=toxic STRATEGY=adaptive SEED=0"

run: build docker-run

build:
	docker build -t $(IMAGE) .

docker-run:
	mkdir -p $(REPORTS)
	docker run --rm --user $$(id -u):$$(id -g) -v $(REPORTS):/app/reports $(IMAGE)
	@echo "Open $(REPORTS)/dashboard.html"

install:
	$(PY) -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.lock

VENV_PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,$(PY))

local:
	PYTHONPATH=src $(VENV_PY) -m mmagent run --out reports

quick:
	PYTHONPATH=src $(VENV_PY) -m mmagent run --quick --out reports

test:
	PYTHONPATH=src $(VENV_PY) -m pytest

tournament:
	PYTHONPATH=src $(VENV_PY) -m mmagent tournament

bench:
	PYTHONPATH=src $(VENV_PY) -m mmagent benchmark

SCENARIO ?= toxic
STRATEGY ?= adaptive
SEED ?= 0
simulate:
	PYTHONPATH=src $(VENV_PY) -m mmagent simulate --scenario $(SCENARIO) --strategy $(STRATEGY) --seed $(SEED) -v

clean:
	rm -rf reports/*.html reports/*.json reports/*.md .pytest_cache .hypothesis
