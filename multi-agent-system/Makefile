# Makefile for Multi-Agent System

.PHONY: help install install-dev test lint format clean run docker-build docker-run

# Default target
help:
	@echo "Available targets:"
	@echo "  install      - Install production dependencies"
	@echo "  install-dev  - Install development dependencies"
	@echo "  test         - Run tests"
	@echo "  lint         - Run linting"
	@echo "  format       - Format code"
	@echo "  clean        - Clean build artifacts"
	@echo "  run          - Run the system"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-run   - Run in Docker"

# Installation
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt
	pip install -e .

# Testing
test:
	pytest tests/ -v --cov=src --cov-report=html

# Code quality
lint:
	flake8 src/ tests/
	mypy src/

format:
	black src/ tests/ cli/
	isort src/ tests/ cli/

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

# Running
run:
	python src/main.py

run-cli:
	python cli/main.py start

# Docker
docker-build:
	docker build -t multi-agent-system .

docker-run:
	docker run -it --rm multi-agent-system

# Development
setup-dev: install-dev
	pre-commit install

# Database
init-db:
	python scripts/setup/setup_database.py

# Backup
backup:
	python scripts/maintenance/backup.sh

# Health check
health:
	python scripts/maintenance/health_check.py