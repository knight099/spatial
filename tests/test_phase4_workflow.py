import pytest

from ai.applications.workflow import SOPWorkflowController
from ai.models import SOPWorkflowRequest


def test_sop_workflow_requires_user_provided_steps_and_advances_one_confirmation_at_a_time():
    workflow = SOPWorkflowController()

    ready = workflow.load(
        SOPWorkflowRequest(
            title="Fixture assembly",
            sop="1. Pick the cup\n2. Place the cup in the fixture\n3. Confirm alignment",
        )
    )
    active = workflow.start(["cup", "bottle"])

    assert ready.stage == "ready"
    assert len(ready.steps) == 3
    assert active.current_step is not None
    assert active.current_step.instruction == "Pick the cup"
    assert active.expected_visible_objects == ["cup"]
    assert workflow.advance(["cup"]).current_step is not None
    status = workflow.status()
    assert status.current_step is not None
    assert status.current_step.index == 2
    workflow.advance(["cup"])
    completed = workflow.advance(["cup"])
    assert completed.stage == "completed"
    assert completed.current_step is None


def test_sop_workflow_refuses_to_start_without_an_approved_sop():
    with pytest.raises(ValueError, match="approved SOP"):
        SOPWorkflowController().start([])
