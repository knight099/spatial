"""The inference runtime boundary.

Generic over what a runtime accepts and returns, so an implementation declares its own
input and output types instead of every call site losing them to `Any`. Written with PEP
695 type parameters, which infer the variance: `InputT` comes out contravariant and
`OutputT` covariant, because a runtime accepting a wider input or returning a narrower
output still satisfies a caller expecting the narrower one.

`batch` takes a `Sequence[InputT]` rather than a `list[InputT]`: `list` is invariant, so a
list parameter would force `InputT` to be invariant too and a `list[HandFrame]` would not
satisfy a runtime declared over a base frame type.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ModelSpec:
    name: str
    version: str
    task: str


class InferenceRuntime[InputT, OutputT](Protocol):
    device: str

    async def run(self, model: ModelSpec, inputs: InputT) -> OutputT: ...

    async def batch(self, model: ModelSpec, inputs: Sequence[InputT]) -> Sequence[OutputT]: ...
