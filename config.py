"""Application configuration loaded from environment variables or Streamlit secrets."""

import os
from pathlib import Path


def _get_setting(name: str, default: str = "") -> str:
    """Read a setting without embedding credentials in source code."""
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        return str(value) if value is not None else default
    except (FileNotFoundError, KeyError, RuntimeError):
        return default


BASE_DIR = Path(__file__).resolve().parent

# Output
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "output")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DeepSeek through its OpenAI-compatible API.
# DEEPSEEK_API_KEY is preferred; LLM_API_KEY remains as a compatibility fallback.
LLM_API_KEY = _get_setting("DEEPSEEK_API_KEY") or _get_setting("LLM_API_KEY")
LLM_BASE_URL = _get_setting("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = _get_setting("LLM_MODEL", "deepseek-chat")
LLM_EXTRACT_TEMPERATURE = float(_get_setting("LLM_EXTRACT_TEMPERATURE", "0.0"))
LLM_CODEGEN_TEMPERATURE = float(_get_setting("LLM_CODEGEN_TEMPERATURE", "0.2"))
LLM_TIMEOUT = float(_get_setting("LLM_TIMEOUT", "120"))

# Simulation
EXEC_TIMEOUT_SEC = float(_get_setting("EXEC_TIMEOUT_SEC", "10"))


def is_llm_configured() -> bool:
    return bool(LLM_API_KEY)
