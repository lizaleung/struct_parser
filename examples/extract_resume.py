"""Extract a structured Candidate from unstructured resume text.

Uses the prompted strategy so it works with any model/provider.

    python examples/extract_resume.py
"""

from typing import List

from pydantic import BaseModel, Field

from llm_client import get_client

from struct_parser import StructParser

RESUME_TEXT = """
JANE DOE
Senior Software Engineer

I'm a backend engineer with 8 years of experience building distributed systems.
Most recently at Acme Corp (2019–present) I led the payments platform team.
Before that, two years at Startup Inc.

Tech I reach for: Python, Go, PostgreSQL, Kafka, and Kubernetes.
"""


class Candidate(BaseModel):
    """A candidate profile parsed from a resume."""

    name: str
    years_experience: int = Field(description="Total years of professional experience.")
    skills: List[str] = Field(description="Technical skills mentioned in the resume.")


def main() -> None:
    client = get_client("anthropic", model="claude-haiku-4-5-20251001")
    parser = StructParser(client, strategy="prompted", max_repairs=2)

    candidate = parser.parse(
        f"Parse this resume into a structured candidate profile:\n\n{RESUME_TEXT}",
        Candidate,
    )

    print(candidate.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
