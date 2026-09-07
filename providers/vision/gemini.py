import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class GeminiToolRun:
    message: str
    explanation: str
    highlight_labels: list[str]
    tool_names: list[str]


class GeminiOCRProvider:
    """Optional Gemini OCR adapter using either API-key or Vertex AI authentication."""

    name = "gemini-ocr"
    prompt = "Transcribe only the readable text in this image. Preserve line breaks. Reply NO_TEXT if none is readable."

    def __init__(
        self,
        use_api_key: bool,
        api_key: str | None,
        project: str | None,
        location: str,
        model: str,
        client_factory: Callable[..., Any] | None = None,
        part_factory: Callable[[bytes, str], Any] | None = None,
    ) -> None:
        self.use_api_key = use_api_key
        self.api_key = api_key
        self.project = project
        self.location = location
        self.model = model
        self._client_factory = client_factory
        self._part_factory = part_factory

    async def extract_text(self, frame: np.ndarray) -> str:
        text = await self.generate(frame, self.prompt)
        return "" if text == "NO_TEXT" else text

    async def describe_scene(self, frame: np.ndarray, goal: str | None = None) -> str:
        goal_context = "" if goal is None else f" The user goal is: {goal}."
        prompt = (
            "Describe only the visible scene relevant to the user goal. "
            "Identify objects, readable text, and useful spatial relationships. "
            "Do not invent details or give safety-critical instructions."
            f"{goal_context}"
        )
        return await self.generate(frame, prompt)

    async def design_application(self, frame: np.ndarray, request: str, scene_summary: str) -> str:
        prompt = (
            "Design a small projected application for the user's request and visible scene. "
            "Return only a JSON object with this exact schema: "
            '{"id":"lowercase-kebab-id","title":"short title","summary":"short summary",'
            '"widgets":[{"id":"lowercase-kebab-id","label":"short label","description":"optional short text",'
            '"kind":"note|task|button"}]}. '
            "Return one to six widgets. Do not include code, URLs, device instructions, or markdown. "
            f"Semantic scene summary: {scene_summary}. User request: {request}"
        )
        return await self.generate(frame, prompt)

    async def plan_projection(
        self,
        frame: np.ndarray,
        instruction: str,
        scene_summary: str,
        visible_objects: list[dict[str, Any]],
    ) -> str:
        prompt = (
            "Create a bounded projected-overlay plan from the user's request and visible scene. "
            "Return only a JSON object with this exact schema: "
            '{"message":"short projected guidance","explanation":"short rationale",'
            '"highlight_labels":["exact visible object label"]}. '
            "Use zero to eight highlight labels, and use only exact labels from the supplied visible-object list. "
            "Never invent objects, procedural instructions, actions outside the overlay, hardware controls, "
            "or claims of physical verification. "
            f"Scene summary: {scene_summary}. User request: {instruction}. "
            f"Visible objects: {json.dumps(visible_objects, ensure_ascii=True)}"
        )
        return await self.generate(frame, prompt)

    async def generate(self, frame: np.ndarray, prompt: str) -> str:
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Unable to encode camera frame for Gemini Vision")
        return await asyncio.to_thread(self._generate, encoded.tobytes(), prompt)

    def _generate(self, image_bytes: bytes, prompt: str) -> str:
        try:
            response = self._client().models.generate_content(
                model=self.model,
                contents=[prompt, self._part(image_bytes)],
            )
        except Exception as error:
            raise RuntimeError(f"Gemini Vision request failed: {error}") from error
        text = getattr(response, "text", None)
        return "" if text is None else str(text).strip()

    def _client(self) -> Any:
        if self.use_api_key:
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is required when GEMINI_USE_API_KEY=true")
            kwargs: dict[str, Any] = {"api_key": self.api_key}
        else:
            if not self.project:
                raise ValueError("GOOGLE_CLOUD_PROJECT is required when GEMINI_USE_API_KEY=false")
            kwargs = {"vertexai": True, "project": self.project, "location": self.location}
        if self._client_factory is not None:
            return self._client_factory(**kwargs)
        try:
            from google import genai
        except ImportError as error:
            raise RuntimeError("Install the optional Gemini dependency: pip install -e '.[gemini]'") from error
        return genai.Client(**kwargs)

    def _part(self, image_bytes: bytes) -> Any:
        if self._part_factory is not None:
            return self._part_factory(image_bytes, "image/jpeg")
        try:
            from google.genai import types
        except ImportError as error:
            raise RuntimeError("Install the optional Gemini dependency: pip install -e '.[gemini]'") from error
        return types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")


class GeminiToolAgentProvider(GeminiOCRProvider):
    """Optional Gemini function-calling adapter restricted to supplied semantic tools."""

    name = "gemini-tool-agent"

    async def plan_with_tools(
        self,
        instruction: str,
        scene_summary: str,
        list_objects: Callable[[], list[dict[str, Any]]],
        find_objects: Callable[[str], list[dict[str, Any]]],
        measure_object: Callable[[str], dict[str, Any]],
    ) -> GeminiToolRun:
        return await asyncio.to_thread(
            self._plan_with_tools,
            instruction,
            scene_summary,
            list_objects,
            find_objects,
            measure_object,
        )

    def _plan_with_tools(
        self,
        instruction: str,
        scene_summary: str,
        list_objects: Callable[[], list[dict[str, Any]]],
        find_objects: Callable[[str], list[dict[str, Any]]],
        measure_object: Callable[[str], dict[str, Any]],
    ) -> GeminiToolRun:
        try:
            from google.genai import types
        except ImportError as error:
            raise RuntimeError("Install the optional Gemini dependency: pip install -e '.[gemini]'") from error

        tool_names: list[str] = []
        highlighted_labels: list[str] = []
        drafted_message: str | None = None

        def list_visible_objects() -> list[dict[str, Any]]:
            tool_names.append("list_visible_objects")
            return list_objects()

        def find_visible_objects(label: str) -> list[dict[str, Any]]:
            tool_names.append("find_visible_objects")
            return find_objects(label)

        def measure_visible_object(object_id: str) -> dict[str, Any]:
            tool_names.append("measure_visible_object")
            try:
                return measure_object(object_id)
            except (RuntimeError, ValueError) as error:
                return {"error": str(error)}

        def draft_projection_message(message: str) -> dict[str, bool]:
            nonlocal drafted_message
            tool_names.append("draft_projection_message")
            drafted_message = message.strip()[:500]
            return {"accepted": bool(drafted_message)}

        def draft_object_highlights(labels: list[str]) -> dict[str, list[str]]:
            tool_names.append("draft_object_highlights")
            highlighted_labels.extend(label.strip() for label in labels[:8] if label.strip())
            return {"accepted_labels": highlighted_labels}

        prompt = (
            "You are a projection-planning agent. Use only the supplied tools when needed. "
            "Draft an overlay message for every request. Draft highlights only for currently visible objects. "
            "Never request hardware control, external actions, procedural safety instructions, or physical verification. "
            f"Scene summary: {scene_summary}. User request: {instruction}"
        )
        try:
            response = self._client().models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[
                        list_visible_objects,
                        find_visible_objects,
                        measure_visible_object,
                        draft_projection_message,
                        draft_object_highlights,
                    ]
                ),
            )
        except Exception as error:
            raise RuntimeError(f"Gemini tool-agent request failed: {error}") from error
        text = str(getattr(response, "text", "") or "").strip()
        return GeminiToolRun(
            message=drafted_message or text or instruction,
            explanation=text or "Gemini created a tool-constrained projection plan.",
            highlight_labels=list(dict.fromkeys(highlighted_labels)),
            tool_names=list(dict.fromkeys(tool_names)),
        )
