"""
Custom CrewAI tools for financial document analysis.

BUGS FIXED:
1. Tool classes inherited from `object` instead of `BaseTool` — caused "tool not callable" error
2. `_run` method was named `run` (missing underscore) — CrewAI requires `_run`
3. Tool `name` and `description` were defined as class methods instead of class attributes
4. PDFExtractionTool was opening file in text mode ("r") instead of binary ("rb")
5. FinancialMetricsCalculatorTool had ZeroDivisionError with no guard when denominator=0
"""

import json
import re
from typing import Optional, Type

from crewai.tools import BaseTool          # BUG FIX: was `from crewai import Tool` which doesn't exist
from pydantic import BaseModel, Field


# ── Input schemas ──────────────────────────────────────────────────────────────

class PDFExtractionInput(BaseModel):
    file_path: str = Field(..., description="Path to the PDF or text financial document")


class MetricsInput(BaseModel):
    financial_data: str = Field(..., description="JSON string of extracted financial data")


class SentimentInput(BaseModel):
    text: str = Field(..., description="Management commentary or MD&A text to analyse")


class VisualizationInput(BaseModel):
    report_data: str = Field(..., description="JSON or Markdown report data to format")


# ── Tools ──────────────────────────────────────────────────────────────────────

class PDFExtractionTool(BaseTool):         # BUG FIX: was `class PDFExtractionTool(object):`
    name: str = "pdf_extraction_tool"     # BUG FIX: was a `@classmethod` property
    description: str = (
        "Extracts text and structured data from PDF or plain-text financial documents. "
        "Input: file path. Output: structured JSON with financials, tables, and text sections."
    )
    args_schema: Type[BaseModel] = PDFExtractionInput

    def _run(self, file_path: str) -> str:  # BUG FIX: was `def run(self, ...)` — must be `_run`
        """Extract content from a financial document."""
        try:
            # Try PDF extraction first
            if file_path.lower().endswith(".pdf"):
                return self._extract_pdf(file_path)
            else:
                return self._extract_text(file_path)
        except FileNotFoundError:
            return json.dumps({"error": f"File not found: {file_path}"})
        except Exception as e:
            return json.dumps({"error": f"Extraction failed: {str(e)}"})

    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF using pypdf."""
        try:
            import pypdf
            extracted = {"financials": {}, "tables": [], "mda": "", "raw_text": ""}
            with open(file_path, "rb") as f:   # BUG FIX: was open(file_path, "r") — PDF is binary
                reader = pypdf.PdfReader(f)
                all_text = []
                for page in reader.pages:
                    all_text.append(page.extract_text() or "")
                full_text = "\n".join(all_text)

            extracted["raw_text"] = full_text
            extracted["financials"] = self._parse_financials(full_text)
            extracted["mda"] = self._extract_mda_section(full_text)
            return json.dumps(extracted, indent=2)
        except ImportError:
            return json.dumps({"error": "pypdf not installed. Run: pip install pypdf"})

    def _extract_text(self, file_path: str) -> str:
        """Extract from plain text file."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return json.dumps({
            "raw_text": text,
            "financials": self._parse_financials(text),
            "mda": self._extract_mda_section(text),
            "tables": [],
            "forward_looking": [],
            "risks": [],
            "footnotes": [],
        }, indent=2)

    def _parse_financials(self, text: str) -> dict:
        """Extract numerical financial figures via regex."""
        patterns = {
            "revenue": r"(?:total\s+)?revenue[:\s]+\$?([\d,]+(?:\.\d+)?)\s*(?:million|billion|M|B)?",
            "net_income": r"net\s+(?:income|profit|earnings)[:\s]+\$?([\d,]+(?:\.\d+)?)",
            "total_assets": r"total\s+assets[:\s]+\$?([\d,]+(?:\.\d+)?)",
            "total_liabilities": r"total\s+liabilities[:\s]+\$?([\d,]+(?:\.\d+)?)",
            "eps": r"earnings\s+per\s+share[:\s]+\$?([\d,]+(?:\.\d+)?)",
            "ebitda": r"ebitda[:\s]+\$?([\d,]+(?:\.\d+)?)",
        }
        results = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                results[key] = match.group(1).replace(",", "")
        return results

    def _extract_mda_section(self, text: str) -> str:
        """Extract MD&A section from document."""
        pattern = r"management.{0,30}discussion.{0,50}analysis(.*?)(?:risk factors|quantitative|item \d|$)"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1)[:5000].strip()
        return ""


class FinancialMetricsCalculatorTool(BaseTool):
    name: str = "financial_metrics_calculator"
    description: str = (
        "Calculates key financial ratios and metrics from extracted financial data. "
        "Input: JSON string of financial figures. Output: computed ratios and anomaly flags."
    )
    args_schema: Type[BaseModel] = MetricsInput

    def _run(self, financial_data: str) -> str:
        """Calculate financial ratios."""
        try:
            data = json.loads(financial_data) if isinstance(financial_data, str) else financial_data
            financials = data.get("financials", data)

            def safe_float(val, default=0.0):
                """BUG FIX: original code crashed with ValueError on empty strings."""
                try:
                    return float(str(val).replace(",", "").replace("$", ""))
                except (ValueError, TypeError):
                    return default

            revenue = safe_float(financials.get("revenue", 0))
            net_income = safe_float(financials.get("net_income", 0))
            total_assets = safe_float(financials.get("total_assets", 0))
            total_liabilities = safe_float(financials.get("total_liabilities", 0))
            equity = total_assets - total_liabilities

            metrics = {}

            # BUG FIX: ZeroDivisionError — every ratio now guarded with `if denominator != 0`
            if revenue != 0:
                metrics["net_margin_pct"] = round((net_income / revenue) * 100, 2)
            else:
                metrics["net_margin_pct"] = None

            if total_assets != 0:
                metrics["return_on_assets_pct"] = round((net_income / total_assets) * 100, 2)
            else:
                metrics["return_on_assets_pct"] = None

            if equity != 0:
                metrics["return_on_equity_pct"] = round((net_income / equity) * 100, 2)
                metrics["debt_to_equity"] = round(total_liabilities / equity, 2)
            else:
                metrics["return_on_equity_pct"] = None
                metrics["debt_to_equity"] = None

            # Anomaly detection
            flags = []
            if metrics.get("net_margin_pct") is not None and metrics["net_margin_pct"] < 0:
                flags.append("NEGATIVE NET MARGIN — company is loss-making")
            if metrics.get("debt_to_equity") is not None and metrics["debt_to_equity"] > 3:
                flags.append(f"HIGH LEVERAGE — D/E ratio of {metrics['debt_to_equity']:.2f}")
            if metrics.get("return_on_equity_pct") is not None and metrics["return_on_equity_pct"] < 5:
                flags.append("LOW ROE — below typical 10-15% benchmark")

            return json.dumps({"metrics": metrics, "flags": flags}, indent=2)

        except json.JSONDecodeError as e:
            return json.dumps({"error": f"Invalid JSON input: {str(e)}"})
        except Exception as e:
            return json.dumps({"error": f"Metrics calculation failed: {str(e)}"})


class SentimentAnalysisTool(BaseTool):
    name: str = "sentiment_analysis_tool"
    description: str = (
        "Performs sentiment and qualitative analysis on management commentary. "
        "Input: text excerpt from MD&A or earnings call. Output: sentiment score and themes."
    )
    args_schema: Type[BaseModel] = SentimentInput

    def _run(self, text: str) -> str:
        """Analyse sentiment of financial text."""
        if not text or not text.strip():
            return json.dumps({"error": "Empty text provided"})

        # Keyword-based sentiment (lightweight; LLM agent will enrich further)
        positive_words = [
            "growth", "record", "exceeded", "strong", "outperform", "expansion",
            "increased", "improved", "momentum", "confident", "opportunity", "robust",
            "solid", "achieved", "delivered", "innovative", "profitable",
        ]
        negative_words = [
            "decline", "loss", "risk", "uncertainty", "challenge", "headwind",
            "decreased", "deteriorat", "concern", "difficult", "weak", "disappointing",
            "pressure", "volatile", "restructur", "impairment", "write-down",
        ]
        hedge_words = [
            "may", "might", "could", "potentially", "subject to", "if", "assuming",
            "forward-looking", "expect to", "anticipate",
        ]

        lower_text = text.lower()
        pos_count = sum(1 for w in positive_words if w in lower_text)
        neg_count = sum(1 for w in negative_words if w in lower_text)
        hedge_count = sum(1 for w in hedge_words if w in lower_text)

        total = pos_count + neg_count
        sentiment_score = round((pos_count - neg_count) / max(total, 1), 3)

        if sentiment_score > 0.3:
            tone = "Positive"
        elif sentiment_score < -0.3:
            tone = "Negative"
        else:
            tone = "Neutral / Mixed"

        confidence = "High" if hedge_count < 3 else ("Medium" if hedge_count < 7 else "Low")

        found_positive = [w for w in positive_words if w in lower_text][:5]
        found_negative = [w for w in negative_words if w in lower_text][:5]

        return json.dumps({
            "sentiment_score": sentiment_score,
            "tone": tone,
            "confidence_in_statements": confidence,
            "positive_signals": found_positive,
            "negative_signals": found_negative,
            "hedging_language_count": hedge_count,
        }, indent=2)


class DataVisualizationTool(BaseTool):
    name: str = "data_visualization_tool"
    description: str = (
        "Formats financial analysis data into clean Markdown reports with tables. "
        "Input: JSON or raw report data. Output: formatted Markdown string."
    )
    args_schema: Type[BaseModel] = VisualizationInput

    def _run(self, report_data: str) -> str:
        """Format data into a Markdown report."""
        try:
            # Try to parse as JSON and build a table
            data = json.loads(report_data)
            lines = ["## Financial Summary\n"]

            if "metrics" in data:
                lines.append("### Key Metrics\n")
                lines.append("| Metric | Value |")
                lines.append("|--------|-------|")
                for k, v in data["metrics"].items():
                    display_val = f"{v}%" if "pct" in k and v is not None else str(v)
                    lines.append(f"| {k.replace('_', ' ').title()} | {display_val} |")
                lines.append("")

            if "flags" in data and data["flags"]:
                lines.append("### ⚠️ Red Flags\n")
                for flag in data["flags"]:
                    lines.append(f"- {flag}")
                lines.append("")

            return "\n".join(lines)

        except (json.JSONDecodeError, TypeError):
            # If not JSON, assume it's already formatted text — return as-is
            return report_data
