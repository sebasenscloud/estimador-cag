from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent

# La estructura en capas de la Sesión 7 (ver ARCHITECTURE.md).
REQUIRED_FILES = [
    "app/__init__.py",
    "app/main.py",
    "app/config.py",
    "app/logging_config.py",
    # api: routers HTTP
    "app/api/__init__.py",
    "app/api/estimations.py",
    "app/api/sessions.py",
    "app/api/ingestion.py",
    # domain: casos de uso y schemas
    "app/domain/__init__.py",
    "app/domain/estimation_service.py",
    "app/domain/session_estimation_service.py",
    "app/domain/schemas/__init__.py",
    "app/domain/schemas/estimation.py",
    # generation: CAG, conversación, agentes, RAG
    "app/generation/cag/exact.py",
    "app/generation/conversation/models.py",
    "app/generation/conversation/compression/policy.py",
    "app/generation/agentic/boss.py",
    "app/generation/rag/embedding/embedder.py",
    # foundation: LLM, prompts, guardrails, adjuntos
    "app/foundation/llm/wrapper.py",
    "app/foundation/guardrails/output.py",
    "app/foundation/prompts/loader.py",
    "app/foundation/prompts/estimation/v1/system.j2",
    "app/foundation/prompts/estimation/v1/user.j2",
    "app/foundation/prompts/estimation/v1/examples.j2",
    "app/ingestion/__init__.py",
    "ARCHITECTURE.md",
    "streamlit_app.py",
    ".env.example",
    ".gitignore",
    "pyproject.toml",
]


@pytest.mark.parametrize("relative_path", REQUIRED_FILES)
def test_required_file_exists(relative_path):
    assert (PROJECT_ROOT / relative_path).is_file(), f"Falta el archivo {relative_path}"


def test_env_file_is_ignored_by_git():
    gitignore_lines = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in gitignore_lines, (
        "El .env debe estar en .gitignore para no subir la API key"
    )
