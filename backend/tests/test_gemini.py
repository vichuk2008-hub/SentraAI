import os
import sys
import types

from app.gemini_service import GEMINI_SERVICE, GeminiService


def test_missing_api_key_uses_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    service = GeminiService()
    result = service.generate("Summarise", {"count": 2}, lambda name, args: {"count": 2}, "Fallback summary")
    assert result["gemini_used"] is False
    assert result["answer"] == "Fallback summary"


def test_invalid_tool_name_is_rejected():
    assert "delete_database" not in GEMINI_SERVICE.status_payload()
    from app.gemini_service import ALLOWED_TOOLS
    assert "show_high_risk_areas" in ALLOWED_TOOLS
    assert "delete_database" not in ALLOWED_TOOLS


def test_api_failure_uses_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    service = GeminiService()

    google = types.ModuleType("google")
    google_genai = types.ModuleType("google.genai")

    class Types:
        class FunctionDeclaration:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Tool:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class GenerateContentConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class Part:
            @staticmethod
            def from_function_response(name, response):
                return {"name": name, "response": response}

    google_genai.types = Types
    google.genai = google_genai

    class BrokenClient:
        def __init__(self, api_key):
            raise RuntimeError("quota unavailable")

    google.genai = google_genai
    google_genai.Client = BrokenClient

    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", google_genai)

    result = service.generate("Summarise", {"count": 2}, lambda name, args: {"count": 2}, "Fallback")
    assert result["gemini_used"] is False
    assert result["answer"] == "Fallback"
    assert service.status_payload()["connection"] == "connection failed"


def test_successful_structured_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    service = GeminiService()

    google = types.ModuleType("google")
    google_genai = types.ModuleType("google.genai")

    class Types:
        class FunctionDeclaration:
            def __init__(self, **kwargs):
                pass

        class Tool:
            def __init__(self, **kwargs):
                pass

        class GenerateContentConfig:
            def __init__(self, **kwargs):
                pass

        class Part:
            @staticmethod
            def from_function_response(name, response):
                return {"name": name, "response": response}

    google_genai.types = Types

    class Response:
        text = '{"answer":"Evidence-grounded summary"}'
        function_calls = None

    class Chat:
        def send_message(self, message):
            return Response()

    class Chats:
        def create(self, model, config):
            assert model == "test-model"
            return Chat()

    class Client:
        def __init__(self, api_key):
            self.chats = Chats()

    google_genai.Client = Client
    google.genai = google_genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", google_genai)

    result = service.generate("Summarise", {"count": 2}, lambda name, args: {"count": 2}, "Fallback")
    assert result["gemini_used"] is True
    assert result["answer"] == "Evidence-grounded summary"


def test_invalid_structured_response_uses_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    service = GeminiService()

    google = types.ModuleType("google")
    google_genai = types.ModuleType("google.genai")

    class Types:
        class FunctionDeclaration:
            def __init__(self, **kwargs): pass
        class Tool:
            def __init__(self, **kwargs): pass
        class GenerateContentConfig:
            def __init__(self, **kwargs): pass
        class Part:
            @staticmethod
            def from_function_response(name, response): return {}

    google_genai.types = Types

    class Response:
        text = '{"answer": null}'
        function_calls = None

    class Chat:
        def send_message(self, message): return Response()

    class Chats:
        def create(self, model, config): return Chat()

    class Client:
        def __init__(self, api_key): self.chats = Chats()

    google_genai.Client = Client
    google.genai = google_genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", google_genai)

    result = service.generate("Summarise", {}, lambda name, args: {}, "Fallback")
    assert result["gemini_used"] is False
    assert result["answer"] == "Fallback"
