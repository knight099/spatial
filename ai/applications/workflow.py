import re

from ai.models import SOPWorkflowRequest, SOPWorkflowStatus, SOPWorkflowStep


class SOPWorkflowController:
    """Runs user-provided standard operating procedures one confirmed step at a time."""

    def __init__(self) -> None:
        self._status = SOPWorkflowStatus()

    def load(self, request: SOPWorkflowRequest) -> SOPWorkflowStatus:
        instructions = self._parse_steps(request.sop)
        if not instructions:
            raise ValueError("Provide at least one SOP step")
        steps = [SOPWorkflowStep(index=index + 1, instruction=instruction) for index, instruction in enumerate(instructions)]
        self._status = SOPWorkflowStatus(stage="ready", title=request.title, steps=steps)
        return self.status()

    def start(self, visible_labels: list[str]) -> SOPWorkflowStatus:
        if not self._status.steps:
            raise ValueError("Provide an approved SOP before starting guided projection")
        self._status = self._with_current_step(stage="active", step_index=0, visible_labels=visible_labels)
        return self.status()

    def advance(self, visible_labels: list[str]) -> SOPWorkflowStatus:
        if self._status.stage != "active" or self._status.current_step is None:
            raise ValueError("Start guided projection before advancing a workflow")
        next_index = self._status.current_step.index
        if next_index >= len(self._status.steps):
            self._status = self._status.model_copy(update={"stage": "completed", "current_step": None, "expected_visible_objects": []})
        else:
            self._status = self._with_current_step(stage="active", step_index=next_index, visible_labels=visible_labels)
        return self.status()

    def pause(self) -> SOPWorkflowStatus:
        if self._status.stage != "active":
            raise ValueError("Only an active workflow can be paused")
        self._status = self._status.model_copy(update={"stage": "paused"})
        return self.status()

    def resume(self, visible_labels: list[str]) -> SOPWorkflowStatus:
        if self._status.stage != "paused" or self._status.current_step is None:
            raise ValueError("Only a paused workflow can be resumed")
        self._status = self._with_current_step(
            stage="active",
            step_index=self._status.current_step.index - 1,
            visible_labels=visible_labels,
        )
        return self.status()

    def rollback(self, visible_labels: list[str]) -> SOPWorkflowStatus:
        if self._status.stage not in {"active", "paused"} or self._status.current_step is None:
            raise ValueError("Only an active or paused workflow can be rolled back")
        previous_index = max(0, self._status.current_step.index - 2)
        self._status = self._with_current_step(stage="active", step_index=previous_index, visible_labels=visible_labels)
        return self.status()

    def clear(self) -> SOPWorkflowStatus:
        self._status = SOPWorkflowStatus()
        return self.status()

    def status(self) -> SOPWorkflowStatus:
        return self._status.model_copy(deep=True)

    def _with_current_step(self, stage: str, step_index: int, visible_labels: list[str]) -> SOPWorkflowStatus:
        step = self._status.steps[step_index]
        instruction = step.instruction.casefold()
        expected = [label for label in visible_labels if label.casefold() in instruction]
        return self._status.model_copy(
            update={
                "stage": stage,
                "current_step": step,
                "expected_visible_objects": expected,
            }
        )

    @staticmethod
    def _parse_steps(sop: str) -> list[str]:
        lines = [line.strip() for line in sop.splitlines() if line.strip()]
        if len(lines) == 1:
            lines = [segment.strip() for segment in re.split(r";+", lines[0]) if segment.strip()]
        return [re.sub(r"^(?:\d+[.)]|[-*•])\s*", "", line).strip() for line in lines if line]
