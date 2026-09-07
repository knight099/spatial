"""A typed OCR result, retiring `OCRProvider.read() -> object`.

`-> object` is pluggable on paper only: every caller has to guess what came back, and a guess
about somebody else's screen is how an inference gets read as a measurement. So a screen read is
a `ScreenTextRead` — the text, the box it was found in, and `Basis.pixels`, always, because OCR
is the inferring half of Stage 10's tree-first rule.

Two absences are the design, both borrowed from `core.verify.scan.LabelRead`:

- **There is nowhere to write an `Outcome`.** No verdict field, no `passed`, no `ok`. Text
  recognised off a screen may cause something to be *drawn* and may never cause a step to pass —
  the Stage 5.5 → 6A gate, restated for a screen instead of a printed label.
- **The text is `UntrustedText`.** A word OCR found is a word somebody else put there.

This module is excluded from the industrial artefact along with `core.computer`, whose `Basis` it
carries: the factory desk reads printed labels through `core.verify.scan`, which is a different
question with a different evidence trail. `providers/ocr/base.py` and `providers/ocr/__init__.py`
stay in every edition and do not import this file.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.computer.models import Basis
from core.do.untrusted import UntrustedSource, UntrustedText


class ScreenTextRead(BaseModel):
    """One run of recognised text, and where on the host's screen it was."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: UntrustedText
    #: Left, top, width, height in the host machine's pixels. Not desk millimetres.
    bounds_px: tuple[int, int, int, int]
    #: How confident the recogniser was, in its own terms. Bounded, and never a verdict.
    confidence: float = Field(ge=0.0, le=1.0)
    read_at_s: float = Field(ge=0.0)
    #: Always `pixels`. A field rather than a constant so a caller reads the basis off the claim.
    basis: Basis = Basis.pixels

    @model_validator(mode="after")
    def _validate(self) -> ScreenTextRead:
        if self.basis is not Basis.pixels:
            raise ValueError("a screen text read is a pixel inference; its basis cannot be set")
        if self.text.source is not UntrustedSource.host_screen:
            raise ValueError(
                f"screen text is {UntrustedSource.host_screen.value!r}, not "
                f"{self.text.source.value!r}"
            )
        return self


@runtime_checkable
class ScreenOCRProvider(Protocol):
    """Recognise text in a screenshot. The typed replacement for `read() -> object`."""

    @property
    def name(self) -> str: ...

    async def read_region(
        self, image: NDArray[np.uint8], at_s: float
    ) -> tuple[ScreenTextRead, ...]: ...


__all__ = ["ScreenOCRProvider", "ScreenTextRead"]
