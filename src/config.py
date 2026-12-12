"""
Model and secret configuration for BuildMind AI.

Supports:
1. Streamlit Cloud / local `.streamlit/secrets.toml` via `st.secrets`
2. Local `.streamlit/secrets.toml` parsed via `tomllib` (for CLI/pytest runs)
3. Local `.env` or environment variables via `python-dotenv`

Always targets Groq's hosted OpenAI `openai/gpt-oss-120b` model.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq

GROQ_MODEL_ID = "openai/gpt-oss-120b"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=False)
load_dotenv(_PROJECT_ROOT.parent / ".env", override=False)


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from st.secrets, secrets.toml, or environment variables."""
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            key = str(st.secrets["GROQ_API_KEY"]).strip()
            if key:
                os.environ["GROQ_API_KEY"] = key
                return key
    except Exception:
        pass

    secrets_file = _PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if secrets_file.exists():
        try:
            data = tomllib.loads(secrets_file.read_text(encoding="utf-8"))
            key = str(data.get("GROQ_API_KEY", "")).strip()
            if key:
                os.environ["GROQ_API_KEY"] = key
                return key
        except Exception:
            pass

    return os.getenv("GROQ_API_KEY", "").strip()


def has_groq_key() -> bool:
    """Return True if a non-empty GROQ_API_KEY is available."""
    return bool(get_groq_api_key())


def get_groq_model(
    temperature: float = 0.0,
    max_tokens: int = 500,
    reasoning_effort: Literal["low", "medium", "high"] = "low",
) -> ChatGroq:
    """
    Return a configured ChatGroq client for `openai/gpt-oss-120b`.

    Note: `openai/gpt-oss-120b` uses reasoning tokens that count toward
    `max_tokens`, so we add a modest buffer (+450) while keeping total token
    reservations compact for Groq's 8,000 TPM free tier.
    """
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` "
            "(or Streamlit Cloud App Settings -> Secrets) or `.env`."
        )

    return ChatGroq(
        model=GROQ_MODEL_ID,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 350,
        reasoning_effort=reasoning_effort,
        max_retries=2,
        timeout=45.0,
    )
