"""
Logging configuration for the TechVest Recruitment Agent.

All log output is written to:
- logs/recruitment.log (rotating file)
- stderr (console)

Log levels:
- INFO: normal operation (node execution, tool calls, approvals)
- WARNING: unexpected but handled conditions
- ERROR: failures that require attention
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "recruitment.log"


def configure_logging() -> None:
    """Set up logging for the application."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # ── File handler (detailed, rotating) ──
    file_handler = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    # ── Console handler (INFO+) ──
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "%(levelname)-8s | %(message)s",
    )
    console_handler.setFormatter(console_fmt)

    # Remove default handlers to avoid duplicates
    root_logger.handlers.clear()

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    # Suppress noisy third-party logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)
    logging.getLogger("langgraph").setLevel(logging.WARNING)

    logging.info("Logging initialised — writing to %s", LOG_FILE)