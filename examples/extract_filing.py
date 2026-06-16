"""Extract structured financial metrics from a messy SEC filing snippet.

Run with a configured provider (needs an API key in your environment):

    python examples/extract_filing.py
"""

from pydantic import BaseModel, Field

from llm_client import get_client

from struct_parser import StructParser

# A deliberately noisy excerpt — numbers in prose, units, footnote markers.
FILING_SNIPPET = """
ITEM 8. FINANCIAL STATEMENTS

In fiscal year 2023, the Company reported total net revenues of $383.3 billion,
a decrease of 3% compared to the prior year. Net income for fiscal 2023 was
$97.0 billion (1). Diluted earnings per share were $6.13.

(1) Fiscal year ends the last Saturday of September.
"""


class FinancialMetrics(BaseModel):
    """Headline financial metrics extracted from a 10-K filing."""

    revenue_usd: float = Field(description="Total net revenue in US dollars (not billions).")
    net_income_usd: float = Field(description="Net income in US dollars (not billions).")
    fiscal_year: int = Field(description="The four-digit fiscal year.")


def main() -> None:
    client = get_client("anthropic", model="claude-haiku-4-5-20251001")
    parser = StructParser(client, strategy="tool_call", max_repairs=2)

    metrics = parser.parse(
        f"Extract the headline financial metrics from this filing:\n\n{FILING_SNIPPET}",
        FinancialMetrics,
    )

    print(metrics.model_dump_json(indent=2))
    print(f"\nRevenue:    ${metrics.revenue_usd:,.0f}")
    print(f"Net income: ${metrics.net_income_usd:,.0f}")
    print(f"Fiscal year: {metrics.fiscal_year}")


if __name__ == "__main__":
    main()
