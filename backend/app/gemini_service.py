import json
import os
import re
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, Optional


ALLOWED_TOOLS = {
    "show_high_risk_areas",
    "count_detected_people",
    "count_detected_vehicles",
    "get_damage_assessment",
    "find_nearby_hospitals",
    "get_available_resources",
    "generate_disaster_summary",
    "generate_assessment_report",
    "get_disaster_map_data",
}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class GeminiService:
    def __init__(self) -> None:
        self.status = {
            "configured": bool(os.getenv("GEMINI_API_KEY")),
            "connection": "not configured" if not os.getenv("GEMINI_API_KEY") else "ready",
            "last_successful_request": None,
            "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            "recent_errors": [],
        }

    def refresh_environment(self) -> None:
        key = os.getenv("GEMINI_API_KEY")
        self.status["configured"] = bool(key)
        self.status["model"] = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        if not key:
            self.status["connection"] = "not configured"

    def status_payload(self) -> Dict:
        self.refresh_environment()
        return dict(self.status)

    def _record_error(self, error: Exception) -> None:
        message = str(error)
        if len(message) > 220:
            message = message[:220]
        self.status["connection"] = "connection failed"
        self.status["recent_errors"] = ([message] + self.status["recent_errors"])[0:5]

    def generate(
        self,
        query: str,
        evidence: Dict,
        tool_dispatcher: Callable[[str, Dict], Dict],
        fallback_answer: str,
    ) -> Dict:
        self.refresh_environment()
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            return {"answer": fallback_answer, "gemini_used": False, "source": "deterministic fallback", "tool": None}

        try:
            from google import genai
            from google.genai import types
        except ImportError:
            self._record_error(RuntimeError("Official google-genai SDK is not installed"))
            return {"answer": fallback_answer, "gemini_used": False, "source": "sdk unavailable fallback", "tool": None}

        declarations = [
            types.FunctionDeclaration(name=name, description=f"Retrieve verified backend evidence for {name.replace('_', ' ')}", parameters={"type": "OBJECT", "properties": {}})
            for name in sorted(ALLOWED_TOOLS)
        ]
        try:
            client = genai.Client(api_key=key)
            chat = client.chats.create(
                model=self.status["model"],
                config=types.GenerateContentConfig(
                    temperature=0,
                    tools=[types.Tool(function_declarations=declarations)],
                    response_mime_type="application/json",
                    system_instruction="You are SENTRA AI evidence assistant. Use only permitted tools and verified backend evidence. Never invent counts, coordinates, facilities, resources, risks or medical facts. Return factual concise JSON.",
                ),
            )
            evidence_json = json.dumps(evidence, ensure_ascii=True)
            response = chat.send_message(
                f"Command: {query}\nVerified backend evidence: {evidence_json}\nSelect the most relevant permitted tool when it is needed. Otherwise use the evidence directly."
            )

            tool_name = None
            tool_result = None
            function_calls = getattr(response, "function_calls", None)
            if function_calls:
                call = function_calls[0]
                tool_name = getattr(call, "name", None)
                if tool_name not in ALLOWED_TOOLS:
                    raise ValueError("Gemini selected a prohibited tool")
                args = getattr(call, "args", {}) or {}
                if not isinstance(args, dict):
                    raise ValueError("Gemini tool arguments must be an object")
                tool_result = tool_dispatcher(tool_name, args)
                if not isinstance(tool_result, dict):
                    raise ValueError("Backend tool returned invalid structured data")
                response = chat.send_message(
                    types.Part.from_function_response(name=tool_name, response={"result": tool_result})
                )

            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned no text response")

            text = text.strip()
            if text.startswith("{"):
                parsed = json.loads(text)
            else:
                match = re.search(r"\{.*\}", text, re.DOTALL)
                parsed = json.loads(match.group(0)) if match else {"answer": text}

            if not isinstance(parsed, dict):
                raise ValueError("Gemini response is not a JSON object")
            answer = parsed.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Gemini response lacks a valid answer")

            self.status["connection"] = "connected"
            self.status["last_successful_request"] = utcnow()
            self.status["recent_errors"] = []
            return {
                "answer": answer.strip(),
                "gemini_used": True,
                "source": "Gemini grounded by verified backend records",
                "tool": tool_name,
            }
        except Exception as error:
            self._record_error(error)
            return {"answer": fallback_answer, "gemini_used": False, "source": "deterministic fallback", "tool": None}


GEMINI_SERVICE = GeminiService()
