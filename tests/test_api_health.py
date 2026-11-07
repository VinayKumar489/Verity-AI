"""
tests/test_api_health.py
~~~~~~~~~~~~~~~~~~~~~~~~
Tests for the Verity AI FastAPI application foundation and health endpoints.
"""
from __future__ import annotations

import subprocess
import sys
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.testclient import TestClient

from verity.api.main import app, create_app
from verity.config import APIConfig, Settings, get_settings


class TestAPIImportAndArchitecture:
    def test_application_imports_successfully(self):
        """FastAPI application instance exists and is configured."""
        assert app is not None
        assert app.title == "Verity AI API"
        assert app.version == "0.1.0"

    def test_heavy_models_not_loaded_on_import(self):
        """
        Verify in a clean process that importing the API module does not
        import heavy ML models or vector stores (sentence_transformers, torch, chromadb, faiss).
        """
        code = (
            "import sys\n"
            "import verity.api.main\n"
            "heavy = [pkg for pkg in ('sentence_transformers', 'torch', 'chromadb', 'faiss') if pkg in sys.modules]\n"
            "if heavy:\n"
            "    print('FAILED:', heavy)\n"
            "    sys.exit(1)\n"
            "sys.exit(0)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, f"Heavy packages unexpectedly loaded during clean API import: {res.stdout} {res.stderr}"


class TestHealthEndpoints:
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)

    def test_root_endpoint_info(self):
        """GET / returns basic application information."""
        response = self.client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Verity AI API"
        assert data["version"] == "0.1.0"
        assert data["status"] == "ok"
        assert data["docs_url"] == "/docs"
        assert "description" in data
        assert "Indian government" in data["description"] or "Verification" in data["description"]

    def test_unversioned_health_endpoint(self):
        """GET /health returns process liveness."""
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "verity-api"
        assert data["version"] == "0.1.0"
        assert "timestamp" in data

    def test_versioned_v1_health_endpoint(self):
        """GET /api/v1/health returns structured v1 health."""
        response = self.client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "verity-api"
        assert data["api_version"] == "v1"
        assert data["version"] == "0.1.0"
        assert "timestamp" in data

    def test_health_does_not_claim_ml_or_external_health(self):
        """
        Health endpoints must only attest process liveness,
        never falsely claiming Gemini, Tavily, Neon, or FAISS are operational.
        """
        for path in ("/", "/health", "/api/v1/health"):
            data = self.client.get(path).json()
            for key in ("gemini", "tavily", "neon", "faiss", "database", "retriever"):
                assert key not in data
            text = str(data).lower()
            assert "gemini" not in text
            assert "tavily" not in text
            assert "neon" not in text

    def test_health_does_not_leak_secrets(self):
        """Health endpoints must not expose secrets or sensitive configuration."""
        for path in ("/", "/health", "/api/v1/health"):
            data = self.client.get(path).json()
            for key in ("api_key", "gemini_api_key", "tavily_api_key", "database_url"):
                assert key not in data

    def test_unknown_routes_return_404(self):
        """Requests to nonexistent paths return HTTP 404."""
        response = self.client.get("/non-existent-route-xyz")
        assert response.status_code == 404
        data = response.json()
        assert data.get("detail") == "Not Found"


class TestAPIDocumentation:
    @classmethod
    def setup_class(cls):
        cls.client = TestClient(app)

    def test_swagger_ui_available(self):
        """GET /docs returns the Swagger UI HTML."""
        response = self.client.get("/docs")
        assert response.status_code == 200
        assert "swagger" in response.text.lower() or "html" in response.text.lower()

    def test_redoc_available(self):
        """GET /redoc returns the ReDoc HTML."""
        response = self.client.get("/redoc")
        assert response.status_code == 200
        assert "redoc" in response.text.lower() or "html" in response.text.lower()

    def test_openapi_json_generated(self):
        """GET /openapi.json returns valid OpenAPI specification schema."""
        response = self.client.get("/openapi.json")
        assert response.status_code == 200
        spec = response.json()
        assert spec.get("openapi", "").startswith("3.")
        assert spec["info"]["title"] == "Verity AI API"
        assert spec["info"]["version"] == "0.1.0"
        paths = spec.get("paths", {})
        assert "/" in paths
        assert "/health" in paths
        assert "/api/v1/health" in paths


class TestCORSConfiguration:
    def test_cors_allowed_origin_preflight(self):
        """OPTIONS request from an allowed origin receives CORS response headers."""
        client = TestClient(app)
        headers = {
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        }
        response = client.options("/api/v1/health", headers=headers)
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert response.headers.get("access-control-allow-credentials") == "true"

    def test_cors_disallowed_origin_preflight(self):
        """OPTIONS request from a disallowed origin does not receive allow-origin header."""
        client = TestClient(app)
        headers = {
            "Origin": "http://untrusted-external-site.com",
            "Access-Control-Request-Method": "GET",
        }
        response = client.options("/api/v1/health", headers=headers)
        assert response.headers.get("access-control-allow-origin") is None

    def test_cors_custom_origins_factory(self):
        """create_app accepts custom Settings with specific CORS origins."""
        custom_settings = Settings(
            api=APIConfig(cors_origins=["https://custom-app.gov.in"])
        )
        custom_app = create_app(settings=custom_settings)
        client = TestClient(custom_app)

        # Allowed custom origin
        res_allowed = client.options(
            "/api/v1/health",
            headers={"Origin": "https://custom-app.gov.in", "Access-Control-Request-Method": "GET"},
        )
        assert res_allowed.headers.get("access-control-allow-origin") == "https://custom-app.gov.in"

        # Localhost is not in this custom origin list
        res_disallowed = client.options(
            "/api/v1/health",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
        )
        assert res_disallowed.headers.get("access-control-allow-origin") is None


class TestErrorHandling:
    def test_validation_error_handler_returns_422(self):
        """Validation errors return structured 422 JSON response."""
        test_app = create_app()

        class BodyPayload(BaseModel):
            query: str
            limit: int

        @test_app.post("/test-validation")
        async def sample_endpoint(payload: BodyPayload):
            return {"query": payload.query}

        client = TestClient(test_app)
        # Send invalid payload (limit is not an int)
        response = client.post("/test-validation", json={"query": "test", "limit": "not_an_int"})
        assert response.status_code == 422
        data = response.json()
        assert data.get("error") == "Validation Error"
        assert "detail" in data

    def test_unhandled_exception_redacts_stack_trace_and_secrets(self):
        """Unhandled 500 exceptions return generic error without leaking sensitive internals."""
        test_app = create_app()

        @test_app.get("/trigger-crash")
        async def crash_endpoint():
            raise RuntimeError("Database connection password secret_pass_xyz failed!")

        # raise_server_exceptions=False tells TestClient to run through the app exception handler
        client = TestClient(test_app, raise_server_exceptions=False)
        response = client.get("/trigger-crash")
        assert response.status_code == 500
        data = response.json()
        assert data == {
            "detail": "Internal server error",
            "error": "Internal Server Error",
        }
        # Secrets and exception trace must NOT be leaked in client response
        assert "secret_pass_xyz" not in response.text
        assert "RuntimeError" not in response.text
        assert "Traceback" not in response.text


class TestZeroCredentialStartup:
    def test_app_runs_without_external_credentials(self, monkeypatch):
        """
        FastAPI application can be instantiated and respond to health checks
        even if all external API keys and database URLs are empty.
        """
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("DATABASE_URL", raising=False)

        empty_settings = Settings(
            gemini_api_key="",
            tavily_api_key="",
            database_url="",
            _env_file=None,
        )
        app_instance = create_app(settings=empty_settings)
        client = TestClient(app_instance)

        res_root = client.get("/")
        assert res_root.status_code == 200
        assert res_root.json()["status"] == "ok"

        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "ok"

        res_v1_health = client.get("/api/v1/health")
        assert res_v1_health.status_code == 200
        assert res_v1_health.json()["status"] == "ok"
