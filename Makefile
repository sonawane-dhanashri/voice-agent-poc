.DEFAULT_GOAL := help
.PHONY: help install check test test-integration lint format typecheck infra-up infra-down ingest booking-service agent eval eval-conversations latency-report kokoro-models spoken-calls

help: ## List the available commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Install dependencies into .venv
	uv sync

check: lint typecheck test ## Run every quality gate

test: ## Run the unit tests
	uv run pytest

test-integration: ## Run tests that load the real embedding model
	uv run pytest -m integration

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-format and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Static type check
	uv run mypy

infra-up: ## Start Qdrant in Docker
	docker compose up -d

infra-down: ## Stop Qdrant (indexed data is kept)
	docker compose down

ingest: ## Rebuild the policy index from data/policies
	uv run python -m voice_agent.knowledge.ingest

booking-service: ## Start the mock booking system
	uv run python -m voice_agent.booking.service

agent: ## Start the voice agent, then open http://localhost:7860
	uv run python -m voice_agent.agent.bot

eval: ## Score policy retrieval against the gold set (no API keys needed)
	uv run python -m voice_agent.evals.retrieval_eval

eval-conversations: ## Run scripted conversations against the live agent (needs keys and services)
	uv run python -m voice_agent.evals.conversation_eval

latency-report: ## Summarise response latency from recorded calls
	uv run python -m voice_agent.observability.latency_report

KOKORO_DIR := var/models/kokoro
KOKORO_RELEASE := https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0

kokoro-models: ## Download the local Kokoro voice model (about 340 MB, optional)
	mkdir -p $(KOKORO_DIR)
	curl -L --fail -o $(KOKORO_DIR)/kokoro-v1.0.onnx $(KOKORO_RELEASE)/kokoro-v1.0.onnx
	curl -L --fail -o $(KOKORO_DIR)/voices-v1.0.bin $(KOKORO_RELEASE)/voices-v1.0.bin

spoken-calls: ## Run the scripted spoken calls against the running agent
	uv run python -m pipecat.evals run evals/voice/demo_english.yaml evals/voice/demo_hindi.yaml \
		--audio --record-dir var/recordings --logs-dir var/evallogs -v
