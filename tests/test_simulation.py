import numpy as np

from core.projection.follow import ProjectionFollowController
from core.projection.models import ProjectionCommand, ProjectionTarget
from devices.cameras.simulated import SimulatedCamera
from devices.projectors.simulated import SimulatedProjector


async def test_simulated_camera_produces_rgb_and_depth():
    camera = SimulatedCamera(width=8, height=4)
    await camera.start()
    frame = await anext(camera.frames())
    await camera.stop()
    assert frame.rgb.shape == (4, 8, 3)
    assert frame.depth.shape == (4, 8)
    assert camera.get_rgb_frame() is not None
    assert np.all(camera.get_depth_frame() == 1)


async def test_simulated_projector_accepts_and_clears_command():
    projector = SimulatedProjector()
    command = ProjectionCommand(overlay="border", target=ProjectionTarget(object_id="phone-1"))
    await projector.project(command)
    assert projector.last_content == command
    await projector.clear()
    assert projector.last_content is None


async def test_projection_follow_uses_semantic_target_after_world_event():
    received: list[ProjectionCommand] = []

    async def emit(command: ProjectionCommand) -> None:
        received.append(command)

    controller = ProjectionFollowController(emit)
    from core.events.models import ObjectMovedEvent
    from core.world.models import WorldObject

    previous = WorldObject(id="phone-1", label="phone", confidence=1, position_2d=(1, 1))
    current = previous.model_copy(update={"position_2d": (2, 2)})
    event = ObjectMovedEvent(object_id="phone-1", previous=previous, current=current)
    command = ProjectionCommand(overlay="border", target=ProjectionTarget(object_id="phone-1"))
    await controller.on_object_moved(event, command)
    assert received == [command]
