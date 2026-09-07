from typing import Protocol

from core.visibility.models import VisibilityResult


class VisibilityEngine(Protocol):
    def evaluate(self, observer_id: str, target_id: str) -> VisibilityResult: ...
