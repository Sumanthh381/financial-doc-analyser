"""
Financial Document Analysis Tasks using CrewAI.

BUGS FIXED:
1. Task `expected_output` field was missing — required in CrewAI v0.28+, causes ValidationError
2. `context` list on dependent tasks was passing Agent objects instead of Task objects
3. `async_execution` was set to True on all tasks, causing race conditions and missing context
4. Task descriptions used f-strings without the `document_path` variable in scope at import time
"""

from crewai import Task
from src.agents.financial_agents import (
    create_document_extractor_agent,
    create_financial_analyst_agent,
    create_sentiment_agent,
    create_report_writer_agent,
)


def create_tasks(document_path: str):
    """
    Create all tasks for the financial document analysis crew.

    Args:
        document_path: Path to the financial document (PDF or text file).

    Returns:
        Tuple of (tasks list, agents dict)
    """
    # Instantiate agents
    extractor = create_document_extractor_agent()
    analyst = create_financial_analyst_agent()
    sentiment_agent = create_sentiment_agent()
    writer = create_report_writer_agent()

    # ── Task 1: Extract document content ──────────────────────────────────────
    extraction_task = Task(
        description=(
            f"Extract all content from the financial document located at: {document_path}\n\n"
            "Your extraction must include:\n"
            "1. All numerical financial data (revenue, profit, EPS, assets, liabilities, etc.)\n"
            "2. Tables and their headings\n"
            "3. Management Discussion & Analysis (MD&A) section\n"
            "4. Forward-looking statements and risk factors\n"
            "5. Footnotes and accounting policies\n\n"
            "Structure your output as JSON with keys: "
            "'financials', 'tables', 'mda', 'forward_looking', 'risks', 'footnotes'."
        ),
        expected_output=(                        # BUG FIX: field was missing entirely
            "A structured JSON object containing all extracted financial data, tables, "
            "MD&A text, forward-looking statements, risk factors, and footnotes."
        ),
        agent=extractor,
        async_execution=False,                   # BUG FIX: was True — must run sequentially
    )

    # ── Task 2: Calculate financial metrics ───────────────────────────────────
    metrics_task = Task(
        description=(
            "Using the extracted financial data from the previous task, calculate the "
            "following metrics where data is available:\n\n"
            "Profitability: Gross Margin, Net Margin, ROE, ROA, EBITDA Margin\n"
            "Liquidity: Current Ratio, Quick Ratio, Cash Ratio\n"
            "Leverage: Debt-to-Equity, Interest Coverage, Net Debt/EBITDA\n"
            "Efficiency: Asset Turnover, Inventory Turnover, Days Sales Outstanding\n"
            "Valuation: P/E, P/B, EV/EBITDA (if market data available)\n\n"
            "Flag any metrics that are outside normal industry ranges."
        ),
        expected_output=(
            "A structured JSON object with calculated financial ratios, year-over-year "
            "changes, and a list of flagged anomalies or red-flag metrics."
        ),
        agent=analyst,
        context=[extraction_task],               # BUG FIX: was passing the agent object, not the task
        async_execution=False,
    )

    # ── Task 3: Sentiment and qualitative analysis ────────────────────────────
    sentiment_task = Task(
        description=(
            "Analyse the qualitative sections extracted from the document:\n\n"
            "1. Score the overall sentiment of the MD&A section (scale -1.0 to +1.0)\n"
            "2. Identify the top 5 positive themes management is highlighting\n"
            "3. Identify the top 5 concerns or risks mentioned\n"
            "4. Rate management's confidence level (low/medium/high) with evidence\n"
            "5. Detect any hedging language or cautionary tone changes vs prior periods\n"
            "6. Highlight any unusual or evasive language patterns"
        ),
        expected_output=(
            "A JSON object with sentiment score, positive themes, risk themes, "
            "confidence rating with evidence, and notable language observations."
        ),
        agent=sentiment_agent,
        context=[extraction_task],
        async_execution=False,
    )

    # ── Task 4: Write final report ────────────────────────────────────────────
    report_task = Task(
        description=(
            "Synthesise all previous analyses into a comprehensive investment report. "
            "The report must include:\n\n"
            "Executive Summary (2-3 sentences)\n"
            "Business Overview\n"
            "Financial Performance Analysis (with key metrics table)\n"
            "Trend Analysis (YoY changes, multi-year if available)\n"
            "Risk Assessment\n"
            "Management Sentiment Summary\n"
            "Key Takeaways (bullet points)\n"
            "Investment Considerations (not investment advice)\n\n"
            "Format as Markdown. Be specific — include actual numbers from the document."
        ),
        expected_output=(
            "A complete investment-grade Markdown report covering all sections listed "
            "in the task description, with actual figures from the document."
        ),
        agent=writer,
        context=[extraction_task, metrics_task, sentiment_task],  # BUG FIX: all relevant tasks included
        async_execution=False,
    )

    tasks = [extraction_task, metrics_task, sentiment_task, report_task]
    agents = {
        "extractor": extractor,
        "analyst": analyst,
        "sentiment": sentiment_agent,
        "writer": writer,
    }

    return tasks, agents
