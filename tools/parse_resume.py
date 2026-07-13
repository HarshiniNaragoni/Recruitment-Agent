"""
Tool: parse_resume

Uses an LLM to perform structured extraction from raw résumé text
into a Pydantic CandidateProfile. This is a **read** tool — safe to
call without human approval.
"""

from __future__ import annotations

import json
import logging
from typing import Type

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from llm import get_llm
from models.candidate import CandidateProfile

logger = logging.getLogger(__name__)

def extract_json(text: str) -> str:
    """
    Extract the first complete JSON object from an LLM response.
    Handles responses like:

    Here is the JSON:
    {
        ...
    }

    or

    ```json
    {
        ...
    }
    ```
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in LLM response.")

    depth = 0
    end = None

    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1

            if depth == 0:
                end = i + 1
                break

    if end is None:
        raise ValueError("Incomplete JSON object in LLM response.")

    return text[start:end]

class ParseResumeInput(BaseModel):
    """Input schema for the parse_resume tool."""

    resume_text: str = Field(
        ..., description="Raw text content of the candidate's résumé"
    )


class ParseResumeOutput(BaseModel):
    """Output schema for the parse_resume tool."""

    profile: CandidateProfile = Field(
        ..., description="Structured candidate profile extracted from the résumé"
    )
    raw_text_snippet: str = Field(
        ..., description="First 500 characters of the original text for audit"
    )


PARSE_SYSTEM_PROMPT = """\
You are a résumé parser. Extract structured information from the résumé text below.

Return ONLY valid JSON matching this schema:
{
  "full_name": "string",
  "email": "string or null",
  "skills": ["string"],
  "years_of_experience": float,
  "education": [
    {
      "degree": "string",
      "institution": "string",
      "year": int or null
    }
  ],
  "projects": [
    {
      "name": "string",
      "description": "string",
      "technologies": ["string"],
      "highlights": ["string"]
    }
  ],
  "experience": [
    {
      "title": "string",
      "company": "string",
      "duration_years": float,
      "description": "string"
    }
  ],
  "certifications": ["string"]
}

Rules:
- Extract every skill mentioned (technical and soft).
- Calculate years_of_experience from the work history.
- If a string field is not found, return an empty string "".
- If a numeric field is not found, return 0.
- If a list field is not found, return [].
- Never return null.
- Do NOT include any text outside the JSON object.
"""


@tool(args_schema=ParseResumeInput)
def parse_resume(resume_text: str) -> dict:
    """
    Extract a structured CandidateProfile from raw résumé text.

    Uses an LLM call to parse unstructured résumé content into
    clean, typed fields. The result is validated against the
    CandidateProfile Pydantic schema before being returned.

    Args:
        resume_text: Raw text content of the candidate's résumé.

    Returns:
        A dictionary with:
            - profile: CandidateProfile instance
            - raw_text_snippet: first 500 chars for audit trail

    Raises:
        ValueError: If the LLM output cannot be parsed into a valid
            CandidateProfile.
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    llm = get_llm()

    try:
        response = llm.invoke(
            [
                {"role": "system", "content": PARSE_SYSTEM_PROMPT},
                {"role": "human", "content": f"Résumé:\n\n{resume_text}"},
            ]
        )

        raw_content = response.content.strip()
        # Strip markdown code fences if present
        if raw_content.startswith("```"):
            raw_content = raw_content.split("\n", 1)[1]
            raw_content = raw_content.rsplit("\n", 1)[0]
            if raw_content.endswith("```"):
                raw_content = raw_content[:-3]
            raw_content = raw_content.strip()

        json_text = extract_json(raw_content)
        data = json.loads(json_text)

        def clean_none(obj):
            if isinstance(obj, dict):
                return {
                    k: clean_none("" if v is None else v)
                    for k, v in obj.items()
                }

            if isinstance(obj, list):
                return [clean_none(i) for i in obj]

            return obj

        data = clean_none(data)

        profile = CandidateProfile.model_validate(data)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse LLM output as JSON: {e}\n"
            f"Raw output: {raw_content[:500]}"
        )
    except Exception as e:
        raise ValueError(
            f"Failed to extract candidate profile: {e}"
        )

    return ParseResumeOutput(
        profile=profile,
        raw_text_snippet=resume_text[:500],
    ).model_dump()


def parse_resume_direct(resume_text: str) -> CandidateProfile:
    """
    Synchronous wrapper for direct (non-tool) use.

    Useful for testing or for calling the parser outside the agent loop.

    Args:
        resume_text: Raw résumé text.

    Returns:
        A validated CandidateProfile.
    """
    result = parse_resume.invoke({"resume_text": resume_text})
    return CandidateProfile.model_validate(result["profile"])