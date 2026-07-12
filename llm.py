"""
OpenRouter LLM factory.

Provides a singleton ChatOpenAI instance configured for OpenRouter
with retry, timeout, and structured output support.
"""

from __future__ import annotations

import functools
from typing import Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config import settings


class LLMConfig(BaseModel):
    """Configuration for the OpenRouter LLM connection."""

    api_key: str = Field(..., description="OpenRouter API key")
    model: str = Field("openai/gpt-4o-mini", description="Model identifier")
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    timeout: int = Field(60, ge=1, description="Request timeout in seconds")
    max_retries: int = Field(3, ge=0, description="Number of retry attempts")


_llm_instance: Optional[ChatOpenAI] = None


def get_llm() -> ChatOpenAI:
    """
    Return a singleton ChatOpenAI instance configured for OpenRouter.

    The instance is created once and cached. It includes:
    - API key from config/settings
    - Temperature 0.2 for consistent tool-calling
    - 60-second timeout
    - Up to 3 automatic retries on failure

    Returns:
        A configured ChatOpenAI instance.

    Raises:
        ValueError: If OPENROUTER_API_KEY is not set.
    """
    global _llm_instance

    if _llm_instance is not None:
        return _llm_instance

    if not settings.OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and add your key."
        )

    _llm_instance = ChatOpenAI(
        max_tokens=1024,
        model=settings.OPENROUTER_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        timeout=60,
        max_retries=3,
        default_headers={
            "HTTP-Referer": "https://techvest-recruitment-agent.local",
            "X-Title": "TechVest Recruitment Agent",
        },
    )

    return _llm_instance


def get_llm_with_tools(tools: list) -> ChatOpenAI:
    """
    Return an LLM instance with tool bindings for function calling.

    Args:
        tools: List of LangChain tool objects to bind.

    Returns:
        A ChatOpenAI instance with tools bound.
    """
    llm = get_llm()
    return llm.bind_tools(tools)


def reset_llm() -> None:
    """Reset the singleton (useful for testing)."""
    global _llm_instance
    _llm_instance = None