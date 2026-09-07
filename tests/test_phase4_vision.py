from collections.abc import Callable

import numpy as np
import pytest

from providers.vision.gemini import GeminiOCRProvider
from providers.vision.qr import QRCodeScanner


class _FakeModels:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return type("Response", (), {"text": "Detected text"})()


class _FakeClient:
    def __init__(self) -> None:
        self.models = _FakeModels()


def _make_api_client_factory(calls: list[dict[str, object]]) -> Callable[..., _FakeClient]:
    def factory(**kwargs: object) -> _FakeClient:
        calls.append(kwargs)
        return _FakeClient()
    return factory


def _make_vertex_client_factory(calls: list[dict[str, object]]) -> Callable[..., _FakeClient]:
    def factory(**kwargs: object) -> _FakeClient:
        calls.append(kwargs)
        return _FakeClient()
    return factory


@pytest.mark.asyncio
async def test_gemini_ocr_uses_api_key_or_vertex_adc_client_configuration():
    api_kwargs: list[dict[str, object]] = []
    vertex_kwargs: list[dict[str, object]] = []
    frame = np.zeros((20, 20, 3), dtype=np.uint8)

    api_provider = GeminiOCRProvider(
        use_api_key=True,
        api_key="test-key",
        project=None,
        location="global",
        model="test-model",
        client_factory=_make_api_client_factory(api_kwargs),
        part_factory=lambda data, mime_type: {"bytes": len(data), "mime_type": mime_type},
    )
    vertex_provider = GeminiOCRProvider(
        use_api_key=False,
        api_key=None,
        project="gebra-ai",
        location="global",
        model="test-model",
        client_factory=_make_vertex_client_factory(vertex_kwargs),
        part_factory=lambda data, mime_type: {"bytes": len(data), "mime_type": mime_type},
    )

    assert await api_provider.extract_text(frame) == "Detected text"
    assert await vertex_provider.extract_text(frame) == "Detected text"
    assert await vertex_provider.describe_scene(frame, "Find the cup") == "Detected text"
    assert await vertex_provider.design_application(frame, "Create a study board", "A cup is visible.") == "Detected text"
    assert await vertex_provider.plan_projection(
        frame,
        "Highlight the cup",
        "A cup is visible.",
        [{"id": "cup-1", "label": "cup"}],
    ) == "Detected text"
    assert api_kwargs == [{"api_key": "test-key"}]
    assert vertex_kwargs == [
        {"vertexai": True, "project": "gebra-ai", "location": "global"},
        {"vertexai": True, "project": "gebra-ai", "location": "global"},
        {"vertexai": True, "project": "gebra-ai", "location": "global"},
        {"vertexai": True, "project": "gebra-ai", "location": "global"},
    ]


def test_gemini_ocr_requires_credentials_for_selected_authentication_mode():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiOCRProvider(True, None, None, "global", "test-model")._client()
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiOCRProvider(False, None, None, "global", "test-model")._client()


def test_qr_scanner_returns_no_codes_for_a_blank_frame():
    assert QRCodeScanner().scan(np.zeros((80, 80, 3), dtype=np.uint8)) == []
