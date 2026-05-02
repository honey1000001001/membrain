.PHONY: help dev install test lint format up down logs clean build

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

dev:  ## Install in development mode
	python -m venv .venv
	.venv/bin/pip install -e ".[all]"

install:  ## Install production dependencies
	python -m venv .venv
	.venv/bin/pip install -e "."

test:  ## Run tests
	.venv/bin/pytest -v --tb=short -x

test-unit:  ## Run unit tests only
	.venv/bin/pytest -v --tb=short -x -m unit

test-integration:  ## Run integration tests only
	.venv/bin/pytest -v --tb=short -x -m integration

test-cov:  ## Run tests with coverage
	.venv/bin/pytest --cov=membrain --cov-report=html --cov-report=term

lint:  ## Run linter
	.venv/bin/ruff check src/ tests/

format:  ## Format code
	.venv/bin/ruff format src/ tests/

mypy:  ## Run type checking
	.venv/bin/mypy src/membrain/

up:  ## Start all services (Docker Compose)
	docker compose up -d
	@echo "Waiting for services..."
	@sleep 5
	@echo "Services started. API at http://localhost:8000"

down:  ## Stop all services
	docker compose down

logs:  ## View Docker logs
	docker compose logs -f --tail=100

logs-api:  ## View API logs
	docker compose logs -f --tail=100 api

logs-worker:  ## View worker logs
	docker compose logs -f --tail=100 worker

ps:  ## Show running services
	docker compose ps

health:  ## Health check
	@curl -s http://localhost:8000/api/v1/health | python -m json.tool

clean:  ## Clean build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ htmlcov/ .coverage

build:  ## Build Docker image
	docker compose build

migrate:  ## Run database migrations
	.venv/bin/alembic upgrade head

migrate-new:  ## Create a new migration
	.venv/bin/alembic revision --autogenerate -m "$(msg)"

seed:  ## Seed test data
	.venv/bin/python scripts/seed_data.py
