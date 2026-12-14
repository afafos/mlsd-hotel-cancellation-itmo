.PHONY: install lint format check test data audit eda baselines models robustness final-test \
	bundle export score serve docker-build docker-run load-test

AS_OF ?= 2017-06-01
IMAGE ?= hotel-cancellation:catboost-v1
BUNDLE ?= bundles/catboost-v1

install:  ## Create .venv with all dependencies and install git hooks
	uv sync
	uv run pre-commit install

lint:  ## Check code without changing files: ruff (lint + format) and mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:  ## Fix lint issues and format code
	uv run ruff check --fix .
	uv run ruff format .

check:  ## Run all pre-commit hooks on all files
	uv run pre-commit run --all-files

test:  ## Check snapshots, splits, metrics, baselines, features, models, pilot replay and the service
	uv run python -m unittest discover -s tests -v

data:  ## Download the Hotel Booking Demand dataset to data/raw/
	uv run python -m hotel_cancellation.data

audit:  ## Print the data facts quoted in the design doc
	uv run python -m hotel_cancellation.audit

eda:  ## Rebuild EDA tables and figures in reports/eda/, including feature-level analysis
	uv run python -m hotel_cancellation.eda

baselines:  ## Score B0/B1 on validation windows and 2016 backtests into reports/baselines/
	uv run python -m hotel_cancellation.baselines

models:  ## Train and validate B2 and CatBoost (stage 2) into reports/models/ and models/
	uv run python -m hotel_cancellation.train

robustness:  ## Checks after the freeze on train/valid: seeds, pilot by period, 14-day blocks, scoring chain
	uv run python -m hotel_cancellation.robustness

final-test:  ## Evaluate the frozen model once on the test period; needs a commit after `make models`
	uv run python -m hotel_cancellation.final_test

bundle:  ## Package the frozen model into BUNDLE after a parity check; a released bundle is never overwritten
	uv run python -m hotel_cancellation.release --output $(BUNDLE)

export:  ## Morning PMS export for AS_OF (default 2017-06-01) from the public CSV into data/exports/
	uv run python -m hotel_cancellation.exports --as-of $(AS_OF)

score:  ## Score the export with the CLI: top-20 list and every candidate into data/exports/; EXCLUDE=<CSV files> skips contacted bookings
	uv run python -m hotel_cancellation.scoring --as-of $(AS_OF) \
		--input data/exports/export-$(AS_OF).csv \
		--output data/exports/list-$(AS_OF).csv \
		--scores data/exports/scores-$(AS_OF).csv \
		$(if $(EXCLUDE),--exclude $(EXCLUDE))

serve:  ## Run the REST API at http://127.0.0.1:8000 (OpenAPI docs at /docs)
	uv run uvicorn hotel_cancellation.api:app --host 127.0.0.1 --port 8000 --workers 2

docker-build:  ## Build the service image with the released bundle
	docker build -t $(IMAGE) .

docker-run:  ## Run the image with the resources of the pilot VM: 2 CPU, 4 GB, port 8000
	docker run --rm -p 8000:8000 --cpus 2 --memory 4g $(IMAGE)

load-test:  ## Load test of the API into reports/load_test/; needs `make data` and `make docker-build`
	uv run python -m hotel_cancellation.loadtest
