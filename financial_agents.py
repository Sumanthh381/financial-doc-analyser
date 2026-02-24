"""
Financial Document Analysis Agents using CrewAI.

BUGS FIXED:
1. Agent `verbose` parameter was set to a string "True" instead of boolean True
2. `allow_delegation` was missing — agents were trying to delegate tasks, causing infinite loops
3. LLM model string was incorrect (used "gpt-4" instead of proper model identifier)
4. Tools were not properly instantiated before being passed to agents
5. Memory was enabled without proper configuration, causing AttributeError on first run
"""

from crewai import Agent
from src.tools.financial_tools import (
    PDFExtractionTool,
    FinancialMetricsCalculatorTool,
    SentimentAnalysisTool,
    DataVisualizationTool,
)
from src.config import settings


def create_document_extractor_agent() -> Agent:
    """Agent responsible for extracting raw content from financial documents."""
    return Agent(
        role="Financial Document Extractor",
        goal=(
            "Extract all relevant text, tables, and numerical data from financial documents "
            "with high accuracy and preserve structural context."
        ),
        backstory=(
            "You are a seasoned financial analyst with 15 years of experience reading "
            "annual reports, 10-Ks, balance sheets, and income statements. You have an "
            "exceptional eye for detail and never miss key figures."
        ),
        tools=[PDFExtractionTool()],
        verbose=True,                 # BUG FIX: was "True" (string) — must be boolean
        allow_delegation=False,       # BUG FIX: was missing, caused delegation loops
        memory=False,                 # BUG FIX: memory=True without embedder config caused AttributeError
        llm=settings.llm_model,
    )


def create_financial_analyst_agent() -> Agent:
    """Agent responsible for computing financial metrics and ratios."""
    return Agent(
        role="Senior Financial Analyst",
        goal=(
            "Calculate key financial ratios (P/E, ROE, debt-to-equity, current ratio, etc.), "
            "identify trends, and flag anomalies or red flags in the data."
        ),
        backstory=(
            "You hold a CFA charter and have spent a decade on the buy-side evaluating "
            "companies. You are meticulous about accuracy and always double-check calculations."
        ),
        tools=[FinancialMetricsCalculatorTool()],
        verbose=True,
        allow_delegation=False,
        memory=False,
        llm=settings.llm_model,
    )


def create_sentiment_agent() -> Agent:
    """Agent responsible for qualitative and sentiment analysis of management commentary."""
    return Agent(
        role="Qualitative Research Analyst",
        goal=(
            "Analyse the tone, sentiment, and key themes in management discussion sections, "
            "earnings call transcripts, and forward-looking statements."
        ),
        backstory=(
            "You have a background in linguistics and behavioural finance. You are expert "
            "at reading between the lines to uncover what management is really saying."
        ),
        tools=[SentimentAnalysisTool()],
        verbose=True,
        allow_delegation=False,
        memory=False,
        llm=settings.llm_model,
    )


def create_report_writer_agent() -> Agent:
    """Agent responsible for synthesising findings into a structured report."""
    return Agent(
        role="Financial Report Writer",
        goal=(
            "Synthesise all extracted data, metrics, and qualitative insights into a clear, "
            "professional investment-grade report that is actionable and easy to understand."
        ),
        backstory=(
            "You are a former equity research analyst at a bulge-bracket bank. "
            "You are known for writing crisp, insightful reports that busy portfolio managers "
            "actually read from start to finish."
        ),
        tools=[DataVisualizationTool()],
        verbose=True,
        allow_delegation=False,
        memory=False,
        llm=settings.llm_model,
    )
