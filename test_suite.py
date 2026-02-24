"""
Test suite for the Financial Document Analyser.
Tests cover tools, config, API endpoints, and database models.
"""

import json
import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch


# ── Tool tests ─────────────────────────────────────────────────────────────────

class TestPDFExtractionTool:
    def setup_method(self):
        from src.tools.financial_tools import PDFExtractionTool
        self.tool = PDFExtractionTool()

    def test_file_not_found_returns_error_json(self):
        result = self.tool._run("/nonexistent/path/file.pdf")
        data = json.loads(result)
        assert "error" in data
        assert "not found" in data["error"]

    def test_extract_plain_text_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Total Revenue: $10,000,000\nNet Income: $1,200,000\n")
            f.write("Management Discussion and Analysis\nThe company performed well.\n")
            path = f.name
        try:
            result = self.tool._run(path)
            data = json.loads(result)
            assert "raw_text" in data
            assert "financials" in data
            assert data["financials"].get("revenue") == "10000000"
        finally:
            os.unlink(path)

    def test_parse_financials_extracts_net_income(self):
        text = "Net Profit: $500,000 for the year ended December 2023"
        result = self.tool._parse_financials(text)
        assert "net_income" in result


class TestFinancialMetricsCalculatorTool:
    def setup_method(self):
        from src.tools.financial_tools import FinancialMetricsCalculatorTool
        self.tool = FinancialMetricsCalculatorTool()

    def test_basic_metrics_calculation(self):
        data = json.dumps({
            "financials": {
                "revenue": "1000000",
                "net_income": "100000",
                "total_assets": "5000000",
                "total_liabilities": "2000000",
            }
        })
        result = json.loads(self.tool._run(data))
        assert result["metrics"]["net_margin_pct"] == 10.0
        assert result["metrics"]["debt_to_equity"] == pytest.approx(2 / 3 * 3, rel=0.01)

    def test_zero_revenue_does_not_raise(self):
        """BUG FIX: ZeroDivisionError when revenue = 0."""
        data = json.dumps({"financials": {"revenue": "0", "net_income": "100000"}})
        result = json.loads(self.tool._run(data))
        assert result["metrics"]["net_margin_pct"] is None

    def test_negative_margin_flagged(self):
        data = json.dumps({
            "financials": {
                "revenue": "1000000",
                "net_income": "-200000",
                "total_assets": "500000",
                "total_liabilities": "100000",
            }
        })
        result = json.loads(self.tool._run(data))
        assert any("NEGATIVE" in f for f in result["flags"])

    def test_invalid_json_returns_error(self):
        result = json.loads(self.tool._run("not-valid-json"))
        assert "error" in result


class TestSentimentAnalysisTool:
    def setup_method(self):
        from src.tools.financial_tools import SentimentAnalysisTool
        self.tool = SentimentAnalysisTool()

    def test_positive_text_scores_positive(self):
        text = "We delivered record revenue growth with strong momentum and outperformed guidance."
        result = json.loads(self.tool._run(text))
        assert result["sentiment_score"] > 0
        assert result["tone"] == "Positive"

    def test_negative_text_scores_negative(self):
        text = "We faced significant challenges and headwinds leading to a decline in revenue and net loss."
        result = json.loads(self.tool._run(text))
        assert result["sentiment_score"] < 0

    def test_empty_text_returns_error(self):
        result = json.loads(self.tool._run(""))
        assert "error" in result


# ── Config tests ───────────────────────────────────────────────────────────────

class TestSettings:
    def test_default_model_is_gpt4o(self):
        """BUG FIX: default model was 'gpt-4' (deprecated)."""
        from src.config import Settings
        s = Settings()
        assert s.llm_model == "gpt-4o"

    def test_temperature_in_valid_range(self):
        """BUG FIX: temperature was 2.0, which is out of range."""
        from src.config import Settings
        s = Settings()
        assert 0.0 <= s.llm_temperature <= 1.0

    def test_missing_api_key_returns_warning(self):
        from src.config import Settings
        s = Settings(openai_api_key="")
        warnings = s.validate_config()
        assert any("OPENAI_API_KEY" in w for w in warnings)


# ── API tests ──────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.api.app import app
    from src.models.database import Base, engine
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(bind=engine)


class TestAPIEndpoints:
    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_list_jobs_empty(self, client):
        response = client.get("/api/v1/jobs")
        assert response.status_code == 200
        assert response.json() == []

    def test_get_nonexistent_job_returns_404(self, client):
        response = client.get("/api/v1/jobs/nonexistent-id")
        assert response.status_code == 404

    def test_upload_unsupported_file_type(self, client):
        response = client.post(
            "/api/v1/analyse",
            files={"file": ("test.docx", b"fake content", "application/octet-stream")},
        )
        assert response.status_code == 400

    def test_create_user(self, client):
        response = client.post(
            "/api/v1/users",
            json={"email": "test@example.com", "name": "Test User"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "test@example.com"
        assert "api_key" in data

    def test_duplicate_user_returns_409(self, client):
        payload = {"email": "dup@example.com", "name": "Dup User"}
        client.post("/api/v1/users", json=payload)
        response = client.post("/api/v1/users", json=payload)
        assert response.status_code == 409

    def test_upload_txt_file_creates_job(self, client):
        with patch("src.api.app.run_analysis_background"):
            response = client.post(
                "/api/v1/analyse",
                files={"file": ("report.txt", b"Total Revenue: $1,000,000\n", "text/plain")},
            )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "pending"
        assert data["filename"] == "report.txt"

    def test_delete_job(self, client):
        with patch("src.api.app.run_analysis_background"):
            create_resp = client.post(
                "/api/v1/analyse",
                files={"file": ("del_test.txt", b"Revenue: $100", "text/plain")},
            )
        job_id = create_resp.json()["id"]
        del_resp = client.delete(f"/api/v1/jobs/{job_id}")
        assert del_resp.status_code == 204
        get_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert get_resp.status_code == 404
