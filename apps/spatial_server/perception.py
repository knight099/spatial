"""One perception iteration and multi-camera hand triangulation.

The loop that drives this lives in `loops.py`: perception runs at its own rate so
fingertip tracking never waits on the slowest step here.
"""

from __future__ import annotations

import asyncio
import logging
import time

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.advisor_runtime import draw_understanding, refresh_understanding
from apps.spatial_server.agent_runtime import refresh_agent
from apps.spatial_server.cast_runtime import refresh_cast
from apps.spatial_server.computer_runtime import refresh_screen
from apps.spatial_server.context import ServerContext
from apps.spatial_server.desk_runtime import maybe_check_drift, observe_desk
from apps.spatial_server.fusion_runtime import refresh_fusion
from apps.spatial_server.guidance_runtime import refresh_guidance
from apps.spatial_server.listen_runtime import drain_microphone
from apps.spatial_server.pilot_runtime import pilot_sink
from apps.spatial_server.proactive_runtime import refresh_proactive
from apps.spatial_server.provision_runtime import refresh_provisioning
from apps.spatial_server.services.measurement import visible_object_labels
from apps.spatial_server.services.projection import workflow_projection_elements
from apps.spatial_server.shell_runtime import (
    handle_shell_interaction,
    refresh_shell,
    shell_ui_elements,
)
from apps.spatial_server.verify_runtime import note_step_progress
from core.config import settings
from core.interaction.hand_triangulation import MultiViewHandTriangulator
from core.interaction.models import HandState
from core.perception.fusion.triangulation import CameraPixelProjector, MultiViewTriangulator
from core.world.bodies import attach_hands
from devices.sensors.base import Observation

logger = logging.getLogger(LOGGER_NAME)


def triangulate_live_hands(
    context: ServerContext,
    hands_by_camera: dict[str, list[HandState]],
    observations: list[Observation],
) -> list[HandState]:
    calibrated_camera_ids = {
        observation.sensor_id
        for observation in observations
        if observation.sensor_id in context.camera_extrinsics and context.intrinsics_repository.load_optional(observation.sensor_id) is not None
    }
    intrinsics = {camera_id: context.intrinsics_repository.load(camera_id) for camera_id in calibrated_camera_ids}
    resolutions = {
        observation.sensor_id: (int(observation.rgb.shape[1]), int(observation.rgb.shape[0]))
        for observation in observations
        if observation.sensor_id in calibrated_camera_ids and observation.rgb is not None
    }
    triangulator = MultiViewHandTriangulator(MultiViewTriangulator(intrinsics, context.camera_extrinsics), resolutions)
    # The triangulator is built before association, not after, because association is now
    # decided by the same geometry: a pairing is accepted because triangulating it produces a
    # hand-shaped hand where both cameras saw one, and refused otherwise.
    associated = context.hand_associator.associate(
        {camera_id: hands for camera_id, hands in hands_by_camera.items() if camera_id in resolutions},
        triangulator,
    )
    triangulated = []
    for association in associated:
        try:
            triangulated.append(triangulator.triangulate(association))
        except ValueError:
            logger.warning("Skipping invalid multi-camera hand triangulation")
    return triangulated


def primary_pixel_projector(context: ServerContext) -> CameraPixelProjector | None:
    """How a world point reaches the primary camera's image, or `None` if it cannot.

    `None` on a desk whose primary camera has no intrinsics or no extrinsics, which is every
    desk that was never commissioned for multi-camera work. The pointer then uses each hand's
    own image coordinates, exactly as it always did.
    """
    camera_id = context.camera.id
    intrinsics = context.intrinsics_repository.load_optional(camera_id)
    extrinsics = context.camera_extrinsics.get(camera_id)
    if intrinsics is None or extrinsics is None:
        return None
    return CameraPixelProjector(
        MultiViewTriangulator({camera_id: intrinsics}, {camera_id: extrinsics}), camera_id
    )


def pointer_hands(hands: list[HandState], primary_hands: list[HandState]) -> list[HandState]:
    """Which hands drive the projected pointer, and it is one set or the other.

    World-frame hands when there are any: their fingertips were triangulated from whichever
    cameras could see them, so the pointer survives the primary camera missing the hand
    entirely as long as it is calibrated. That is defect 7 — before this, adding a camera did
    not improve the projection at all.

    Otherwise the primary camera's own 2D hands, which is every single-camera desk.

    Deliberately not a per-hand mix of the two. A triangulated hand and the primary camera's
    view of the same physical hand carry different ids, so both would drive a pointer and one
    finger would produce two hover targets and two clicks. Deciding that two ids are one hand
    is association's job, not this function's, and until association can say so the honest
    choice is the better frame for all of them. Secondary cameras' 2D hands are never here:
    their pixels are in another camera's image, and the desk homography would place them
    somewhere on the desk with complete confidence.
    """
    world_framed = [hand for hand in hands if hand.has_3d]
    return world_framed if world_framed else list(primary_hands)


async def refresh_body(
    context: ServerContext,
    observation: Observation | None,
    hands: list[HandState],
) -> None:
    """The operator's pose, on the cycles the pose provider runs, and whose hands are whose.

    Costs one attribute read on a desk with `holistic_enabled` off, which is every desk today,
    and one decimation check on a desk with it on: the provider itself decides whether this
    cycle runs, so the decision cannot drift between call sites.

    A cycle that produced no body leaves the last known one in place. `MediaPipeHolisticProvider`
    returns `None` both for a skipped cycle and for nobody in frame, deliberately: clearing the
    body on a cycle nobody looked would make the pose flicker at the decimation rate, and
    "nobody is at the desk" is not something a pose model measured.
    """
    if context.holistic is None or observation is None:
        return
    body = await context.holistic.detect(observation)
    if body is None:
        return
    context.world.update_body(
        attach_hands(body, hands, max_wrist_distance_m=settings.holistic_hand_attach_distance_m)
    )


async def detect_hands_per_camera(
    context: ServerContext, observations: list[Observation]
) -> dict[str, list[HandState]]:
    """Every camera's hands, each through its own detector, all at once.

    Gathered rather than awaited in a loop: these are `to_thread` calls into native code
    that releases the GIL, and three cameras at ~20 ms each do not fit a 33.3 ms perception
    period one after another. A camera with no detector is absent from the result rather
    than present with an empty list — "we did not look" is not "there was no hand".

    An exception from any camera leaves this function, which is deliberate: `gather`'s
    default surfaces the first one to `perception_cycle`, where it is counted. A detector
    that has started refusing frames is a broken desk, not a quiet one.
    """
    pairs = [
        (observation, context.hand_detectors[observation.sensor_id])
        for observation in observations
        if observation.sensor_id in context.hand_detectors
    ]
    if not pairs:
        return {}
    detected = await asyncio.gather(*(detector.detect(observation) for observation, detector in pairs))
    return {
        observation.sensor_id: list(hands)
        for (observation, _), hands in zip(pairs, detected, strict=True)
    }


async def perception_cycle(context: ServerContext) -> None:
    """One iteration of the perception pipeline; the loop itself lives in loops.py.

    Every failure is swallowed so one bad frame cannot stop the desk, and counted on
    the context so the swallow is observable: `context.perception_failures` must stay
    at zero on a healthy cycle.
    """
    loop_started = time.perf_counter()
    try:
        # Listening rides the slow loop deliberately: a model turn takes seconds, and
        # `fast_loop`'s budgets are single-digit milliseconds. Off unless
        # `SPATIAL_LISTEN_ENABLED`, and a no-op with no microphone attached.
        await drain_microphone(context)
        # Before the camera work, and outside the `if observations:` branch below: a desk
        # awaiting provisioning must say so whether or not it has a camera, and it is the
        # one panel that has to appear before anybody can do anything else.
        await refresh_provisioning(context, now_s=time.monotonic())
        observations = [item for camera_source in context.cameras if (item := camera_source.get_observation()) is not None]
        if observations:
            if len(context.cameras) > 1:
                fused_results = await context.fusion_runtime.process(observations)
                result = fused_results[-1] if fused_results else None
                context.fusion_diagnostics.last_skew_ms = context.fusion_runtime.diagnostics.last_skew_ms
                context.fusion_diagnostics.fused_groups = context.fusion_runtime.diagnostics.fused_groups
                context.fusion_diagnostics.degraded_groups = context.fusion_runtime.diagnostics.degraded_groups
                context.fusion_diagnostics.rejected_observations = context.fusion_runtime.diagnostics.rejected_observations
            else:
                result = await context.perception.process(observations[0])
            if result is None:
                # Was `sleep(1/30); continue`; the loop's period is now the caller's,
                # and PERCEPTION_LOOP_HZ is the same 30 Hz, so the cadence is unchanged.
                return
            context.world.apply_perception(result)
            for observation in observations:
                intrinsics = (
                    context.latest_intrinsics
                    if observation.sensor_id == context.camera.id and context.latest_intrinsics is not None
                    else context.intrinsics_repository.load_optional(observation.sensor_id)
                )
                projection = context.depth_observation_ingestor.ingest(
                    observation,
                    intrinsics,
                    context.camera_extrinsics.get(observation.sensor_id),
                )
                if projection is not None:
                    context.world.ingest_room_point_cloud(projection.point_cloud)
                point_cloud = context.point_cloud_observation_ingestor.ingest(
                    observation,
                    context.sensor_extrinsics.get(observation.sensor_id)
                    or context.sensor_extrinsics_repository.load_optional(observation.sensor_id),
                )
                if point_cloud is not None:
                    context.world.ingest_room_point_cloud(point_cloud)
            primary_observation = next((item for item in observations if item.sensor_id == context.camera.id), None)
            hands_by_camera = await detect_hands_per_camera(context, observations)
            primary_hands = hands_by_camera.get(context.camera.id, [])
            if hands_by_camera and len(observations) > 1:
                detected_hands = list(primary_hands)
                for observation in observations:
                    if observation.sensor_id == context.camera.id:
                        continue
                    detected_hands.extend(
                        hand.model_copy(update={"id": f"{observation.sensor_id}:{hand.id}"})
                        for hand in hands_by_camera.get(observation.sensor_id, [])
                    )
                triangulated_hands = triangulate_live_hands(context, hands_by_camera, observations)
                # Fusion is handed the *triangulated* hands, which is defect 5: it only ever
                # considers a hand that carries `wrist_position_3d` and `landmarks_3d`, and it
                # used to be handed the raw 2D detections, where nothing is eligible. It
                # returned `[]` on every frame of every desk, so the stable across-frame ids
                # it exists to issue were never issued. The triangulated hands are not also
                # appended raw: one physical hand must reach the world once.
                fused_hands = context.hand_fusion.fuse(triangulated_hands)
                hands = fused_hands + [
                    hand
                    for hand in detected_hands
                    if hand.wrist_position_3d is None or hand.landmarks_3d is None
                ]
            else:
                hands = list(primary_hands)
            context.world.update_hands(hands)
            await refresh_body(context, primary_observation, hands)
            # Desk Sense rides the slow loop deliberately: occupancy answers "is this
            # spot free", which changes at the speed of a hand putting something down,
            # and the fast loop's budgets are measured in single-digit milliseconds.
            desk_t_s = time.monotonic()
            observed = observe_desk(
                context,
                primary_observation.rgb if primary_observation is not None else None,
                list(primary_hands),
                desk_t_s,
            )
            maybe_check_drift(context, list(primary_hands), desk_t_s)
            # Guidance rides the slow loop for the same reason Desk Sense does: a work
            # instruction changes when a part moves or a step advances, not at camera rate,
            # and `fast_loop`'s budgets are single-digit milliseconds. It costs nothing at
            # all until a procedure has been loaded.
            await refresh_guidance(context, observed=observed)
            # The shell rides the slow loop for the same reason, and costs one comparison
            # on a desk that has none: panels move when a hand moves one, not at camera
            # rate, and `fast_loop`'s budgets are single-digit milliseconds.
            await refresh_shell(context, observed=observed)
            # Cast panes ride the slow loop too, and own their own throttle on top of it: a grab
            # is a screenshot and an encode, which is tens of milliseconds, and `fast_loop`'s
            # budgets are single-digit. It costs one comparison until `cast_enabled`. No
            # `observed` argument — a pane shows a host window and does not care what the camera
            # can see of the desk.
            await refresh_cast(context)
            # Immediately after, so the window a temporal check is judged over starts at the
            # step it is about rather than at the start of the procedure.
            note_step_progress(context, desk_t_s)
            # The vision advisor rides the slow loop for the third time for the same reason, and
            # is rate-limited on top of it: a model takes hundreds of milliseconds to say what it
            # thinks is on the desk, and nothing waits on the answer. It costs one comparison
            # until `vision_advisor` names one. The frame is the normalized albedo the desk
            # observation just produced — never the raw camera frame, which has our own projected
            # panels on it — and it is `None` when there was no observation to normalize.
            await refresh_understanding(
                context,
                frame=context.desk_sense.last_frame if observed else None,
                calibration=context.latest_planar_calibration,
            )
            # And drawn, marked as an opinion. Here rather than in `fast_loop` for the same
            # reason the asking is: this reads a scene and may broadcast, and a model's answer
            # changes at `vision_advisor_interval_s`, not at camera rate.
            await draw_understanding(context)
            # And the machine beside the desk is read here, before the agent rather than after
            # it, so a turn is shown this cycle's screen and not the last one's. Never in
            # `fast_loop`: a screen grab is tens of milliseconds against single-digit budgets,
            # and it is rate-limited again by `computer_screen_interval_s` on top of this loop —
            # a screen read at camera rate is a recording. One comparison until
            # `computer_use_enabled`.
            await refresh_screen(context, now_s=desk_t_s)
            # Then what the desk believes connects the two: after the screen, because half of
            # every link is the structure that read produced, and before the agent, because a
            # turn is shown this cycle's claims. Never in `fast_loop` — a link is a claim about
            # two things being the same thing, and re-deciding one at camera rate makes the store
            # churn rather than settle, which is why it is throttled again by `fusion_interval_s`.
            # One comparison until `fusion_enabled`.
            await refresh_fusion(context, now_s=desk_t_s)
            # Then what the desk chose to say about any of it. After fusion, because a confirmed
            # link is one of the six bases a suggestion may cite, and never in `fast_loop`: a
            # suggestion is a sentence somebody reads standing up, and re-deciding one at camera
            # rate would be a flicker rather than a sentence. The interruption budget's own gap is
            # tens of seconds on top of this loop. One comparison until `proactive_enabled`.
            await refresh_proactive(context, now_s=desk_t_s)
            # The agent rides the slow loop for the same reason, and sleeps on top of it: one
            # turn is a model call, a gateway call and two readings of the desk, and nothing
            # here runs unless the context this cycle assembled differs from the last one. It
            # costs one comparison until `agent_runtime_enabled`. Last of the four, because
            # what it is shown includes the advisor's answer that the two calls above produced.
            await refresh_agent(context, now_s=desk_t_s)
            if any(hand.has_3d for hand in hands):
                context.three_d_interaction.update(hands)
            if context.latest_planar_calibration is not None:
                interaction_started = time.perf_counter()
                interaction_events = context.planar_interaction.update(
                    pointer_hands(hands, list(primary_hands)),
                    context.latest_planar_calibration,
                    context.camera.get_resolution(),
                    [
                        *context.planar_surface.elements(context.latest_planar_calibration),
                        # The panel chrome, so a dwell can land on a title bar. Appended
                        # rather than merged into the surface controller: those elements are
                        # the desk's own UI, these are drawn by whoever owns the workspace,
                        # and one list with two owners is how a stale target survives a close.
                        *shell_ui_elements(context),
                    ],
                    projector=primary_pixel_projector(context),
                )
                for event in interaction_events:
                    context.planar_surface.consume(event)
                    # A touch on a panel asks for the same mutation a phrase would, and
                    # asks for a redraw rather than performing one; `shell_runtime.py` says
                    # why it does not enter the gateway.
                    handle_shell_interaction(context, event)
                    context.scene_agent.record_interaction(event)
                    if event.type == "pointer.click" and event.payload.get("action") == "workflow_next":
                        try:
                            status = context.sop_workflow.advance(visible_object_labels(context))
                            if status.stage == "active":
                                context.planar_surface.set_agent_elements(workflow_projection_elements(context, status, context.latest_planar_calibration))
                            else:
                                context.planar_surface.clear_agent_elements()
                        except ValueError:
                            logger.warning("Workflow advance ignored because no active workflow was available")
                context.interaction_validation.observe(
                    interaction_events,
                    (time.perf_counter() - interaction_started) * 1000,
                )
                # What dwell cost the operator, read straight after the update that moved it:
                # `DwellPhase.activated` is true for exactly one update, so this is the only
                # place both transitions can be seen. Counted always; emitted only on a desk
                # with pilot telemetry configured, which is no desk in this repository.
                context.dwell_metrics.observe(
                    context.planar_interaction.dwell_states(),
                    sink=pilot_sink(context),
                    at_s=desk_t_s,
                )
            now = time.monotonic()
            if now - context.perception_last_report_s >= 1.0:
                labels = [item.label for item in result.objects]
                logger.info(
                    "perception frame sensor=%s backend=%s detections=%d labels=%s hands=%d hand_ids=%s world_objects=%d loop_ms=%.1f",
                    observations[0].sensor_id,
                    settings.vision_backend,
                    len(result.objects),
                    labels,
                    len(hands),
                    [hand.id for hand in hands],
                    len(list(context.world.objects.all())),
                    (time.perf_counter() - loop_started) * 1000,
                )
                context.perception_last_report_s = now
    except Exception:
        # The loop must keep running on a real desk, so this stays a swallow — but a
        # counted one: one log line per iteration was the only evidence a total
        # perception failure produced, and nothing read it.
        context.perception_failures += 1
        logger.exception("perception loop failed; continuing")
