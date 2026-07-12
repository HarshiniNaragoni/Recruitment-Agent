"""
Configuration module for the TechVest Recruitment Agent.

Loads environment variables from a .env file (if present) and provides
a single source of truth for all application settings.

Usage:
    from config import settings
    print(settings.OPENROUTER_API_KEY)
    print(settings.OPENROUTER_MODEL)
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

from logging_config import configure_logging

# Initialise logging at import time
configure_logging()


# ---------------------------------------------------------------------------
# Load .env file if it exists – pydantic-settings can do this too, but we
# do it explicitly so the user gets a clear message when the file is missing.
# ---------------------------------------------------------------------------
_env_path = Path(".env")
if _env_path.exists():
    load_dotenv(_env_path, override=True)
else:
    print(
        "[config] No .env file found. "
        "Copy .env.example to .env and fill in your credentials.",
        file=sys.stderr,
    )


class _Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Every field below corresponds to a key in .env (or the OS environment).
    When a field has `...` as the default it is **required**.
    """

    model_config = SettingsConfigDict(
        env_file=None,  # loaded manually above
        extra="ignore",
        frozen=True,
    )

    # ------------------------------------------------------------------
    # Required
    # ------------------------------------------------------------------
    OPENROUTER_API_KEY: str

    # ------------------------------------------------------------------
    # Optional (sensible defaults)
    # ------------------------------------------------------------------
    OPENROUTER_MODEL: str = "openai/gpt-4o-mini"


# ---------------------------------------------------------------------------
# Singleton – import once and reuse
# ---------------------------------------------------------------------------
settings = _Settings()  # type: ignore[call-arg]

# ---------------------------------------------------------------------------
# Graceful failure if the API key is missing / empty
# ---------------------------------------------------------------------------
if not settings.OPENROUTER_API_KEY:
    print(
        "\n"
        "╔══════════════════════════════════════════════════════════════╗\n"
        "║  OPENROUTER_API_KEY is not set.                            ║\n"
        "║                                                            ║\n"
        "║  1. Copy .env.example → .env                                ║\n"
        "║  2. Get your key at https://openrouter.ai/keys              ║\n"
        "║  3. Paste it into .env:                                     ║\n"
        "║       OPENROUTER_API_KEY=sk-or-v1-...                       ║\n"
        "╚══════════════════════════════════════════════════════════════╝\n",
        file=sys.stderr,
    )
    sys.exit(1)