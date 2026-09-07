import re
from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.main import app
from core.calibration.models import CameraExtrinsics, CameraIntrinsics, PlanarCalibration
from core.calibration.persistence import (
    CameraExtrinsicsRepository,
    CameraIntrinsicsRepository,
    PlanarCalibrationRepository,
    SensorExtrinsicsRepository,
)
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.persistence.phase4 import Phase4Repository
from core.world.models import WorldObject

# Routes added after the Stage 0 split. The fixture stays the pre-refactor truth — a
# route that vanishes from it still fails — and every later endpoint is listed here
# explicitly, so growth is a deliberate edit rather than a regenerated file.
ROUTES_ADDED_AFTER_THE_SPLIT = {
    ("/api/desk/calibrate", "POST"),
    ("/api/desk/scale", "POST"),
    ("/api/desk/state", "GET"),
    ("/api/desk/dwell", "POST"),
}
# Stage 3's capability gateway. Listed separately from the desk routes above so the
# inventory says which stage grew the surface and by how much.
DO_ROUTES = {
    ("/api/do/login", "POST"),
    ("/api/do/logout", "POST"),
    ("/api/do/token", "POST"),
    ("/api/do/skills", "GET"),
    ("/api/do/confirm", "POST"),
    ("/api/do/execute", "POST"),
    ("/api/do/undo", "GET"),
    ("/api/do/undo", "POST"),
    ("/api/do/audit", "GET"),
}
# Stage 4's listener. Three desk-local routes and three that borrow a session; named
# one by one for the same reason `DO_ROUTES` is.
LISTEN_ROUTES = {
    ("/api/listen/state", "GET"),
    ("/api/listen/mute", "POST"),
    ("/api/listen/unmute", "POST"),
    ("/api/listen/arm", "POST"),
    ("/api/listen/disarm", "POST"),
    ("/api/listen/text", "POST"),
}
# Stage 5's two, and deliberately only two: loading a procedure is `guidance.load` through
# the gateway, and listing candidate documents is `files.list`, so neither is a route.
GUIDANCE_ROUTES = {
    ("/api/guidance/state", "GET"),
    ("/api/guidance/content/{content_hash}", "GET"),
}
# Stage 5.5's two, and deliberately only two: starting a unit, checking a step, resolving one
# and sealing a record all act, so all four are skills through the gateway.
VERIFY_ROUTES = {
    ("/api/verify/state", "GET"),
    ("/api/verify/record/{unit_serial}", "GET"),
}
# Stage 5.7's two, and deliberately only two: one read that never returns the pairing code,
# and one claim that answers 410 for the rest of the desk's life.
PROVISION_ROUTES = {
    ("/api/provision/state", "GET"),
    ("/api/provision/claim", "POST"),
}
# Stage 5.8's one, and deliberately only one: what a vision advisor perceived is a read, and a
# detection reaching the desk is a `surface.*` skill through the gateway rather than a POST here.
UNDERSTANDING_ROUTES = {
    ("/api/understanding/state", "GET"),
}
# Stage 6A's one, added after the licence reached the running gateway. A read: renewing a
# licence replaces a file and restarts a desk, so there is nothing here that acts.
EDITION_ROUTES = {
    ("/api/edition/state", "GET"),
}
# Stage 6B's two, and deliberately only two: opening, moving, resizing, closing, pinning,
# recalling, saving and deleting a layout all change what the operator is looking at, so all
# eleven are `shell.*` skills through the gateway.
SHELL_ROUTES = {
    ("/api/shell/workspace", "GET"),
    ("/api/shell/setups", "GET"),
}
# Stage 7's two, and deliberately only two: opening, moving and closing a pane all start or stop
# grabbing somebody's screen, so each is a skill through the gateway. The image read is the one
# route on this server that needs a session, and the route module's own docstring says why.
# Spelled without naming that module's file: the industrial build's text prune would read it plus
# a nearby package name as this suite auditing a package the edition omits, and drop the suite.
CAST_ROUTES = {
    ("/api/cast/state", "GET"),
    ("/api/cast/image/{content_hash}", "GET"),
}
# Stage 9's two, and deliberately only two: both are reads. Asking the agent for something is
# a spoken turn or a `SkillRequest` the gateway may refuse, never a route that acts, and a
# context is *assembled* from what the desk owns rather than handed in by a caller.
AGENT_RUNTIME_ROUTES = {
    ("/api/agent/state", "GET"),
    ("/api/agent/context", "GET"),
}
# Stage 10's one, and deliberately only one, and a read: moving a cursor, pressing a chord,
# closing a window, launching an application and opening a page are five skills through the
# gateway, each with a capability, a tier and an audit line. A route that drove somebody's machine
# would be all of that authority with none of that behind it.
COMPUTER_ROUTES = {
    ("/api/computer/state", "GET"),
}
# Stage 11's one, and deliberately only one, and a read. The one thing a caller might want to
# write is "yes, those two are the same thing" — and that is `fusion.confirm_link` through the
# gateway, because an operator's confirmation is the only basis that ever reads 1.0.
FUSION_ROUTES = {
    ("/api/fusion/links", "GET"),
}
# Stage 12's one, and deliberately only one, and a read. The one thing a caller might want to
# write is "yes, do that" — and that is a `SkillRequest` through the gateway, held for the same
# window a spoken mutating phrase is held for. A route that acted on an offer would be the
# authority this whole stage refused.
PROACTIVE_ROUTES = {
    ("/api/proactive/state", "GET"),
}
# Long enough to pass the gateway's minimum, and only ever used here.
APPROVER_SECRET = "test approver secret"
GATEWAY_SECRET = "sixteen bytes at least, honestly"


def test_health_and_world_endpoints(tmp_path, monkeypatch):
    context: ServerContext = app.state.context
    monkeypatch.setattr(context, "intrinsics_repository", CameraIntrinsicsRepository(tmp_path))
    extrinsics_repository = CameraExtrinsicsRepository(tmp_path)
    extrinsics_repository.save(
        CameraExtrinsics(
            camera_id="sim-rgb-camera",
            world_frame="CHARUCO_BOARD",
            camera_to_world_matrix=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]],
            reprojection_error_px=0.2,
        )
    )
    monkeypatch.setattr(context, "extrinsics_repository", extrinsics_repository)
    monkeypatch.setattr(context, "sensor_extrinsics_repository", SensorExtrinsicsRepository(tmp_path))
    monkeypatch.setattr(context, "planar_calibration_repository", PlanarCalibrationRepository(tmp_path))
    test_repository = Phase4Repository(f"sqlite:///{tmp_path / 'phase4.db'}")
    test_repository.initialize()
    test_repository.append("device_camera_selection", "primary", '{"device_index": 1}')
    test_repository.append(
        "device_projector_profile",
        "active",
        '{"projector_id": "browser-projector", "resolution": [1920, 1080]}',
    )
    monkeypatch.setattr(context, "phase4_repository", test_repository)
    monkeypatch.setattr(context, "do", DoRuntime())
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    # A subdirectory, not `tmp_path` itself: the calibration repository above reads
    # every `*.json` in `tmp_path`, and a credentials file there is not a calibration.
    do_root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_file_root", do_root / "files")
    monkeypatch.setattr(settings, "do_audit_path", do_root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", do_root / "credentials.json")
    write_credential(
        settings.do_credentials_path,
        "ada",
        APPROVER_SECRET,
        Role.approver,
        display_name="Ada",
        iterations=12,
    )
    monkeypatch.setitem(context.__dict__, "gemini_ocr", None)
    monkeypatch.setitem(context.__dict__, "gemini_scene", None)
    monkeypatch.setattr(
        context,
        "latest_intrinsics",
        CameraIntrinsics(
            camera_id="sim-rgb-camera",
            image_size=(640, 480),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        ),
    )
    monkeypatch.setattr(context, "latest_planar_calibration", None)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/health").json()["status"] == "ok"
        # The Phase-4 projection agent needs a session now: those six verbs draw on the desk and
        # append a record, and an anonymous caller is not an operator. Unauthenticated is 401 —
        # not 403 and not a silent success — and the same session serves the whole flow below.
        assert client.post("/api/agent/observe", json={}).status_code == 401
        assert client.post("/api/agent/approve").status_code == 401
        assert client.delete("/api/agent").status_code == 401
        agent_login = client.post(
            "/api/do/login", json={"principal_id": "ada", "secret": APPROVER_SECRET}
        )
        assert agent_login.status_code == 200
        agent = {"Authorization": f"Bearer {agent_login.json()['session_id']}"}
        discovered_cameras = client.get("/api/devices/cameras")
        assert discovered_cameras.status_code == 200
        assert discovered_cameras.json()[0]["driver"] == "simulation"
        assert client.post("/api/devices/cameras/0/connect").status_code == 409
        device_readiness = client.get("/api/devices/readiness")
        assert device_readiness.status_code == 200
        assert device_readiness.json()["physical_projection_verified"] is False
        assert device_readiness.json()["requires_operator_validation"] is True
        projector_devices = client.get("/api/devices/projectors")
        assert projector_devices.status_code == 200
        assert projector_devices.json()[0]["transport"] == "simulated"
        assert client.put("/api/devices/projectors/browser", json={}).status_code == 409
        assert client.get("/api/records/device_camera_selection/primary").status_code == 200
        assert client.get("/api/records/device_projector_profile/active").status_code == 200
        assert client.get("/api/world").json()["objects"] == []
        ai_response = client.post("/api/ai/query", json={"query": "list objects"})
        assert ai_response.status_code == 200
        assert ai_response.json()["tool_calls"][0]["name"] == "list_objects"
        assert client.post("/api/ai/query", json={"query": "   "}).status_code == 422
        assert client.post("/api/scene/intent", json={"goal": "Find a cup"}).json() == {"goal": "Find a cup"}
        scene = client.post("/api/scene/understand", json={})
        assert scene.status_code == 200
        assert scene.json()["goal"] == "Find a cup"
        assert scene.json()["source"] == "local-semantic-world"
        assert client.post("/api/scene/understand", json={"use_gemini": True}).status_code == 409
        assert client.post("/api/agent/plan", json={"instruction": "highlight the cup"}, headers=agent).status_code == 409
        observed = client.post("/api/agent/observe", json={}, headers=agent)
        assert observed.status_code == 200
        assert observed.json()["stage"] == "awaiting_goal"
        assert client.post("/api/workflow/start").status_code == 409
        application_plan = client.post(
            "/api/agent/application",
            json={"request": "Read chapter one; write summary; review notes"},
            headers=agent,
        )
        assert application_plan.status_code == 200
        assert application_plan.json()["plan"]["actions"][0]["kind"] == "application"
        assert len(application_plan.json()["plan"]["actions"][0]["application"]["widgets"]) == 3
        planned_agent = client.post(
            "/api/agent/plan", json={"instruction": "highlight the cup"}, headers=agent
        )
        assert planned_agent.status_code == 200
        assert planned_agent.json()["stage"] == "pending_approval"
        assert client.post("/api/agent/approve", headers=agent).status_code == 409
        vision_scan = client.post("/api/vision/scan", json={"ocr": False})
        assert vision_scan.status_code == 200
        assert vision_scan.json()["qr_codes"] == []
        assert client.post("/api/vision/scan", json={"ocr": True}).status_code == 409
        assert client.get("/api/world").json()["sensors"] == ["sim-rgb-camera"]
        assert client.get("/api/diagnostics/camera").json()["camera_id"] == "sim-rgb-camera"
        multi_projector = client.get("/api/projection/multi-projector/diagnostics")
        assert multi_projector.status_code == 200
        assert multi_projector.json()["fail_safe_active"] is True
        assert client.get("/api/diagnostics/fusion").json()["max_skew_ms"] == 50.0
        assert client.get("/api/diagnostics/interaction").json() == {
            "three_d_hand_count": 0,
            "state": "idle",
            "active_grabs": [],
            "pointing_relationships": [],
        }
        rebuilt_room = client.post("/api/room/rebuild")
        assert rebuilt_room.status_code == 200
        assert rebuilt_room.json()["id"] == "room"
        assert client.get("/api/room").json() == rebuilt_room.json()
        saved_room = client.post("/api/room/save")
        assert saved_room.status_code == 200
        snapshots = client.get("/api/room/snapshots").json()
        assert snapshots[0]["room_id"] == "room"
        assert client.post(f"/api/room/snapshots/{snapshots[0]['id']}/restore").json() == saved_room.json()
        assert client.post("/api/room/snapshots/999999/restore").status_code == 404
        restored_room = client.post("/api/room/room/restore")
        assert restored_room.status_code == 200
        assert restored_room.json() == saved_room.json()
        manual_surface = {
            "id": "manual-note",
            "type": "paper",
            "origin": {"x": 0, "y": 0, "z": 0},
            "normal": {"x": 0, "y": 0, "z": 1},
            "confidence": 1.0,
        }
        assert client.put("/api/room/surfaces/manual-note", json=manual_surface).status_code == 200
        assert client.put("/api/room/surfaces/other-id", json=manual_surface).status_code == 422
        assert client.delete("/api/room/surfaces/manual-note").json()["id"] == "manual-note"
        assert client.delete("/api/room/surfaces/manual-note").status_code == 404
        room_diagnostics = client.get("/api/room/diagnostics")
        assert room_diagnostics.status_code == 200
        assert room_diagnostics.json()["ready_for_metric_reconstruction"] is False
        assert client.get("/api/room/depth-ingestion").json()["enabled"] is False
        assert client.get("/api/room/point-cloud-ingestion").json()["enabled"] is False
        room_objects = client.get("/api/room/objects")
        assert room_objects.status_code == 200
        assert set(room_objects.json()) == {
            "room_id",
            "inside_bounds_ids",
            "outside_bounds_ids",
            "unlocalized_ids",
        }
        occupancy = client.get("/api/room/occupancy")
        assert occupancy.status_code == 200
        assert occupancy.json()["status"] in {"ready", "unavailable", "too_large"}
        mesh = client.get("/api/room/mesh")
        assert mesh.status_code == 200
        assert mesh.json()["status"] in {"ready", "unavailable", "too_large"}
        assert client.get("/api/room/mesh.obj").status_code == 409
        safety_zones = client.get("/api/room/safety-zones")
        assert safety_zones.status_code == 200
        assert set(safety_zones.json()) == {"room_id", "zones", "protected_surface_ids"}
        semantic_validation = client.get("/api/room/semantic-validation")
        assert semantic_validation.status_code == 200
        assert semantic_validation.json()["status"] == "ready"
        point_cloud = {
            "sensor_id": "depth-sim",
            "frame_id": "frame-1",
            "points": [{"x": 0, "y": 0, "z": 0}],
        }
        assert client.put("/api/room/point-clouds/depth-sim", json=point_cloud).status_code == 200
        assert client.put("/api/room/point-clouds/other-sensor", json=point_cloud).status_code == 422
        assert client.post("/api/room/scan/capture").status_code == 409
        scan = client.post("/api/room/scan/lab-scan/start")
        assert scan.status_code == 200
        assert scan.json()["status"] == "active"
        scan_capture = client.post("/api/room/scan/capture")
        assert scan_capture.status_code == 200
        assert scan_capture.json()["captured_frame_count"] == 1
        assert client.post("/api/room/scan/capture").json()["skipped_duplicate_frame_count"] == 1
        assert client.post("/api/room/scan/save").status_code == 200
        assert client.post("/api/room/scan/lab-scan/restore").json()["captured_frame_count"] == 1
        assert client.get("/api/room/scan/snapshots").json()[0]["scan_id"] == "lab-scan"
        assert client.get("/api/room/scan/coverage").json()["unclassified_points"] == 1
        assert client.get("/api/room/scan/evidence").json()["status"] == "unavailable"
        assert client.get("/api/room/scan/fused").json()["input_point_count"] == 1
        assert client.get("/api/room/scan/fused.ply").headers["content-type"] == "application/x-ply"
        assert client.get("/api/room/scan/planes").json()["status"] == "unavailable"
        assert client.get("/api/room/scan/plane-patch").json()["status"] == "unavailable"
        assert client.get("/api/room/scan/plane-segments").json()["status"] == "unavailable"
        assert client.get("/api/room/scan/plane-segments/semantic-review").json()["status"] == "unavailable"
        assert client.get("/api/room/scan/plane-patch/readiness").json()["ready"] is False
        assert client.get("/api/room/scan/plane-patch/semantic-hint").json()["status"] == "unavailable"
        assert client.post("/api/room/scan/plane-patch/promote", json={"surface_id": "scan-floor", "surface_type": "floor", "approved": True}).status_code == 409
        assert client.post("/api/room/scan/plane-segments/1/promote", json={"surface_id": "scan-floor", "surface_type": "floor", "approved": True}).status_code == 409
        assert client.get("/api/room/point-clouds").json()["source_count"] == 1
        fused_point_cloud = client.get("/api/room/point-clouds/fused")
        assert fused_point_cloud.status_code == 200
        assert fused_point_cloud.json()["fused_point_count"] == 1
        assert client.get("/api/room/point-clouds/fused.ply").headers["content-type"] == "application/x-ply"
        assert client.get("/api/room/point-clouds/planes").json()["status"] == "unavailable"
        assert client.get("/api/room/point-clouds/plane-patch").json()["status"] == "unavailable"
        assert client.get("/api/room/point-clouds/plane-segments").json()["status"] == "unavailable"
        assert client.get("/api/room/point-clouds/plane-segments/semantic-review").json()["status"] == "unavailable"
        assert client.get("/api/room/point-clouds/readiness").json()["ready_for_metric_reconstruction"] is False
        assert client.get("/api/room/point-clouds/plane-patch/readiness").json()["ready"] is False
        assert client.get("/api/room/point-clouds/plane-patch/semantic-hint").json()["status"] == "unavailable"
        promotion = {"surface_id": "suggested-floor", "surface_type": "floor", "approved": False}
        assert client.post("/api/room/point-clouds/plane-patch/promote", json=promotion).status_code == 409
        promotion["approved"] = True
        assert client.post("/api/room/point-clouds/plane-patch/promote", json=promotion).status_code == 409
        assert client.post("/api/room/point-clouds/plane-segments/1/promote", json=promotion).status_code == 409
        camera_point_cloud = {
            "sensor_id": "unregistered-depth",
            "frame_id": "camera-frame",
            "coordinate_frame": "CAMERA:unregistered-depth",
            "points": [{"x": 0, "y": 0, "z": 0}],
        }
        assert client.put("/api/room/point-clouds/unregistered-depth/register", json=camera_point_cloud).status_code == 409
        monkeypatch.setattr(
            context,
            "latest_intrinsics",
            CameraIntrinsics(
                camera_id="sim-rgb-camera",
                image_size=(2, 2),
                matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                reprojection_error_px=0.0,
            ),
        )
        monkeypatch.setattr(
            context,
            "camera_extrinsics",
            {
                "sim-rgb-camera": CameraExtrinsics(
                    camera_id="sim-rgb-camera",
                    world_frame="WORLD",
                    camera_to_world_matrix=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    reprojection_error_px=0.2,
                )
            },
        )
        depth_frame = {
            "sensor_id": "sim-rgb-camera",
            "frame_id": "depth-frame-1",
            "depth_m": [[1.0, 0.0], [0.0, 2.0]],
        }
        depth_response = client.put("/api/room/depth-frames/sim-rgb-camera/register", json=depth_frame)
        assert depth_response.status_code == 200
        assert depth_response.json()["point_count"] == 2
        assert depth_response.json()["depth_projection"]["below_min_depth_count"] == 2
        assert depth_response.json()["depth_projection"]["rectified"] is False
        right_intrinsics = CameraIntrinsics(
            camera_id="stereo-right",
            image_size=(2, 2),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        )
        monkeypatch.setattr(
            context.intrinsics_repository,
            "load_optional",
            lambda camera_id: right_intrinsics if camera_id == "stereo-right" else None,
        )
        monkeypatch.setattr(
            context,
            "camera_extrinsics",
            {
                "sim-rgb-camera": CameraExtrinsics(
                    camera_id="sim-rgb-camera",
                    world_frame="WORLD",
                    camera_to_world_matrix=[
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    reprojection_error_px=0.2,
                ),
                "stereo-right": CameraExtrinsics(
                    camera_id="stereo-right",
                    world_frame="WORLD",
                    camera_to_world_matrix=[
                        [1.0, 0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    reprojection_error_px=0.2,
                ),
            },
        )
        stereo_response = client.put(
            "/api/room/stereo-disparity/sim-rgb-camera/register",
            json={
                "left_sensor_id": "sim-rgb-camera",
                "right_sensor_id": "stereo-right",
                "frame_id": "stereo-frame-1",
                "disparity_px": [[1.0, 0.0], [0.0, 2.0]],
                "rectified": True,
            },
        )
        assert stereo_response.status_code == 200
        assert stereo_response.json()["point_count"] == 2
        assert stereo_response.json()["stereo_projection"]["baseline_m"] == 1.0
        assert stereo_response.json()["stereo_projection"]["non_positive_disparity_count"] == 2
        lidar_extrinsics = client.put(
            "/api/calibration/sensor-extrinsics/lidar-1",
            json={
                "sensor_id": "lidar-1",
                "coordinate_frame": "LIDAR:lidar-1",
                "world_frame": "WORLD",
                "sensor_to_world_matrix": [
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "registration_error_m": 0.01,
            },
        )
        assert lidar_extrinsics.status_code == 200
        assert client.get("/api/calibration/extrinsics/sensors").json()["extrinsics"]["lidar-1"]["coordinate_frame"] == "LIDAR:lidar-1"
        lidar_response = client.put(
            "/api/room/lidar-point-clouds/lidar-1/register",
            json={
                "sensor_id": "lidar-1",
                "frame_id": "lidar-frame-1",
                "coordinate_frame": "LIDAR:lidar-1",
                "points": [{"x": 0.0, "y": 0.0, "z": 1.0}],
            },
        )
        assert lidar_response.status_code == 200
        assert lidar_response.json()["coordinate_frame"] == "WORLD"
        assert lidar_response.json()["source_coordinate_frame"] == "LIDAR:lidar-1"
        assert lidar_response.json()["registration_error_m"] == 0.01
        monkeypatch.setattr(
            context,
            "latest_intrinsics",
            CameraIntrinsics(
                camera_id="sim-rgb-camera",
                image_size=(640, 480),
                matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                reprojection_error_px=0.0,
            ),
        )
        assert client.get("/api/calibration/extrinsics/cameras").json()["extrinsics"]["sim-rgb-camera"]["reprojection_error_px"] == 0.2
        frame = client.get("/api/camera/frame")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        stream = client.get("/api/camera/stream?max_frames=1")
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert b"--frame" in stream.content
        board = client.get("/api/calibration/charuco/board")
        assert board.status_code == 200
        assert board.headers["content-type"] == "image/png"
        printable_board = client.get("/api/calibration/charuco/board.svg")
        assert printable_board.status_code == 200
        assert printable_board.headers["content-type"] == "image/svg+xml"
        assert 'width="200.0mm"' in printable_board.text
        assert 'height="280.0mm"' in printable_board.text
        projector_target = client.get("/api/calibration/projector/target.svg")
        assert projector_target.status_code == 200
        assert projector_target.headers["content-type"] == "image/svg+xml"
        assert "(65, 65)" in projector_target.text
        preview = client.get("/api/calibration/charuco/preview")
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/jpeg"
        preview_stream = client.get("/api/calibration/charuco/stream?max_frames=1")
        assert preview_stream.status_code == 200
        assert preview_stream.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert b"--frame" in preview_stream.content
        assert client.get("/api/calibration/charuco/session").json()["active"] is False
        calibration = client.post(
            "/api/calibration/planar",
            json={
                "calibration_id": "desk-1-projector-1",
                "desk_id": "desk-1",
                "projector_id": "projector-1",
                "camera_points": [[100, 100], [500, 100], [500, 300], [100, 300]],
                "desk_points": [[0, 0], [1, 0], [1, 0.5], [0, 0.5]],
                "projector_points": [[200, 120], [1200, 120], [1200, 620], [200, 620]],
            },
        )
        assert calibration.status_code == 200
        selected_calibration = client.put(
            "/api/projection/multi-projector/projector-1/active-calibration/desk-1-projector-1",
        )
        assert selected_calibration.status_code == 200
        assert selected_calibration.json()["calibration_id"] == "desk-1-projector-1"
        assert calibration.json()["camera_to_desk_inlier_count"] == 4
        readiness = client.get("/api/calibration/fusion/readiness").json()
        assert readiness["ready_for_planar_fusion"] is False
        assert readiness["cameras"][0]["planar_ready"] is True
        assert readiness["cameras"][0]["triangulation_ready"] is True
        context.world.objects.upsert(
            WorldObject(
                id="cup-1",
                label="cup",
                confidence=0.9,
                bounding_box=(0.1, 0.1, 0.2, 0.2),
            )
        )
        measurement = client.get("/api/measure/cup-1")
        assert measurement.status_code == 200
        assert measurement.json()["width_m"] > 0
        assert client.post("/api/ai/query", json={"query": "measure cup"}).json()["tool_calls"][0]["name"] == "measure_object"
        assert client.get("/api/calibration/planar/desk-1-projector-1").status_code == 200
        loaded_workflow = client.post(
            "/api/workflow/sop",
            json={"title": "Fixture assembly", "sop": "1. Pick the cup\n2. Place the cup in the fixture"},
        )
        assert loaded_workflow.status_code == 200
        assert loaded_workflow.json()["stage"] == "ready"
        assert client.post("/api/workflow/start").status_code == 409
        # Approval needs a signed-in approver. It used to need only an `X-Spatial-Role`
        # header, which any caller could send; unauthenticated is now 401, not 403.
        assert client.post("/api/workflow/sop/approve").status_code == 401
        signed_in = client.post("/api/do/login", json={"principal_id": "ada", "secret": APPROVER_SECRET})
        assert signed_in.status_code == 200
        assert signed_in.json()["role"] == "approver"
        approver = {"Authorization": f"Bearer {signed_in.json()['session_id']}"}
        approved_workflow = client.post("/api/workflow/sop/approve", headers=approver)
        assert approved_workflow.status_code == 200
        started_workflow = client.post("/api/workflow/start")
        assert started_workflow.status_code == 200
        assert started_workflow.json()["current_step"]["index"] == 1
        workflow_projection = client.get("/api/projection/preview.svg")
        assert "Step 1 of 2" in workflow_projection.text
        assert "AI: cup" in workflow_projection.text
        advanced_workflow = client.post("/api/workflow/advance")
        assert advanced_workflow.status_code == 200
        assert advanced_workflow.json()["current_step"]["index"] == 2
        assert client.delete("/api/workflow").json()["stage"] == "needs_sop"
        monkeypatch.setattr(context, "latest_planar_calibration", None)
        projection = client.get("/api/projection/preview.svg?calibration_id=desk-1-projector-1")
        assert projection.status_code == 200
        assert projection.headers["content-type"] == "image/svg+xml"
        assert 'data-action="open_folder"' in projection.text
        refreshed_agent = client.post("/api/agent/observe", json={}, headers=agent)
        assert refreshed_agent.status_code == 200
        cup_plan = client.post(
            "/api/agent/plan", json={"instruction": "highlight the cup"}, headers=agent
        )
        assert cup_plan.status_code == 200
        assert cup_plan.json()["plan"]["actions"][0]["object_ids"] == ["cup-1"]
        approved_agent = client.post("/api/agent/approve", headers=agent)
        assert approved_agent.status_code == 200
        assert approved_agent.json()["stage"] == "applied"
        projection_with_agent = client.get("/api/projection/preview.svg")
        assert "AI: cup" in projection_with_agent.text
        assert client.delete("/api/agent", headers=agent).json()["stage"] == "idle"
        interaction_status = client.get("/api/interaction/status").json()
        assert interaction_status["hovered"] == {}
        assert interaction_status["surface"] == {"folder_open": False}
        validation_started = client.post("/api/interaction/validation/start").json()
        assert validation_started["validation"]["active"] is True
        validation_stopped = client.post("/api/interaction/validation/stop").json()
        assert validation_stopped["validation"]["active"] is False
        session = client.post("/api/calibration/charuco/session")
        assert session.status_code == 200
        assert session.json()["minimum_observations"] == 8
        assert session.json()["planar_calibration"] is None


def test_startup_restores_latest_planar_calibration_for_primary_camera(tmp_path, monkeypatch):
    context: ServerContext = app.state.context
    planar_repository = PlanarCalibrationRepository(tmp_path)
    planar_repository.save(
        PlanarCalibration(
            id="saved-desk-mapping",
            camera_id="sim-rgb-camera",
            desk_id="desk-1",
            projector_id="sim-projector",
            camera_to_desk_matrix=[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
            desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            camera_to_desk_error=0.0,
            desk_to_projector_error_px=0.0,
        )
    )
    monkeypatch.setattr(context, "intrinsics_repository", CameraIntrinsicsRepository(tmp_path))
    monkeypatch.setattr(context, "extrinsics_repository", CameraExtrinsicsRepository(tmp_path))
    monkeypatch.setattr(context, "planar_calibration_repository", planar_repository)
    test_repository = Phase4Repository(f"sqlite:///{tmp_path / 'phase4.db'}")
    test_repository.initialize()
    monkeypatch.setattr(context, "phase4_repository", test_repository)
    monkeypatch.setattr(context, "latest_intrinsics", None)
    monkeypatch.setattr(context, "latest_planar_calibration", None)

    with TestClient(app) as client:
        assert client.get("/api/calibration/charuco/session").json()["planar_calibration"]["id"] == "saved-desk-mapping"
        status = client.get("/api/calibration/planar/cameras").json()
        assert status["world_desk_id"] == "desk-1"
        assert status["calibrations"]["sim-rgb-camera"]["id"] == "saved-desk-mapping"


def test_create_app_exposes_every_route_the_fixture_records() -> None:
    """The fixture is the pre-refactor truth. Comparing the factory against
    main.app would be a tautology, because main.app IS the factory's product."""
    from pathlib import Path

    from apps.spatial_server.app import create_app

    fixture = Path(__file__).parent / "data" / "route_inventory.txt"
    expected = {
        (line.rsplit(" ", 1)[0], line.rsplit(" ", 1)[1])
        for line in fixture.read_text().splitlines()
        if line.strip()
    }

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }

    assert actual == (
        expected
        | ROUTES_ADDED_AFTER_THE_SPLIT
        | DO_ROUTES
        | LISTEN_ROUTES
        | GUIDANCE_ROUTES
        | VERIFY_ROUTES
        | PROVISION_ROUTES
        | UNDERSTANDING_ROUTES
        | EDITION_ROUTES
        | SHELL_ROUTES
        | CAST_ROUTES
        | AGENT_RUNTIME_ROUTES
        | COMPUTER_ROUTES
        | FUSION_ROUTES
        | PROACTIVE_ROUTES
    )


def test_the_do_routes_are_listed_as_deliberate_growth() -> None:
    """Stage 3's nine routes, named one by one rather than counted.

    A regenerated inventory would accept a route nobody meant to add. This asserts the
    exact set, so adding or dropping one is an edit here as well as in the router.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(DO_ROUTES) == 9
    assert DO_ROUTES <= actual
    assert {path for path, _ in actual if path.startswith("/api/do/")} == {
        path for path, _ in DO_ROUTES
    }
    assert ("/api/do/audit", "POST") not in actual  # the audit log has no write verb


def test_the_listen_routes_are_listed_as_deliberate_growth() -> None:
    """Stage 4's six routes, named rather than counted — and no audio verb among them."""
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(LISTEN_ROUTES) == 6
    assert LISTEN_ROUTES <= actual
    assert {path for path, _ in actual if path.startswith("/api/listen/")} == {
        path for path, _ in LISTEN_ROUTES
    }
    # No upload, no websocket, no streaming verb: audio never reaches a route.
    assert ("/api/listen/audio", "POST") not in actual
    assert ("/ws/listen", "WS") not in actual


def test_the_guidance_routes_are_listed_as_deliberate_growth() -> None:
    """Stage 5 adds two read-only routes, and no route that acts.

    Loading a procedure replaces what the person at the desk is following, so it goes
    through `DoGateway` as the `guidance.load` skill — not through a route of its own. This
    asserts the absence by name: a `POST /api/guidance/load` appearing later fails here.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(GUIDANCE_ROUTES) == 2
    assert GUIDANCE_ROUTES <= actual
    assert {path for path, _ in actual if path.startswith("/api/guidance/")} == {
        path for path, _ in GUIDANCE_ROUTES
    }
    assert ("/api/guidance/load", "POST") not in actual
    assert ("/api/guidance/procedures", "GET") not in actual


def test_the_shell_adds_no_mutating_route() -> None:
    """Two reads, and every verb that would arrange a panel absent by name.

    A panel moving is a `shell.*` skill: one authorisation path, one audit line, one reverser.
    A `POST /api/shell/panels` would move a panel on the route's own authority, which is the
    thing CLAUDE.md forbids and what Stage 5 and Stage 5.5 each refused before this.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(SHELL_ROUTES) == 2
    assert SHELL_ROUTES <= actual
    # Every `/api/shell/` path there is, so a third fails here rather than passing unlisted.
    assert {path for path, _ in actual if path.startswith("/api/shell/")} == {
        path for path, _ in SHELL_ROUTES
    }
    for path, _ in SHELL_ROUTES:
        assert {verb for candidate, verb in actual if candidate == path} == {"GET"}, path
    for path in (
        "/api/shell/panels",
        "/api/shell/workspace",
        "/api/shell/setups",
        "/api/shell/setups/recall",
    ):
        for verb in ("POST", "PUT", "PATCH", "DELETE"):
            assert (path, verb) not in actual, f"{verb} {path}"


def test_the_edition_route_reads_and_never_acts() -> None:
    """One route, one verb. A licence is renewed by replacing a file, not over HTTP.

    Both halves, for the reason the verify assertion has both: the read is present, and every
    verb that would swap, renew or revoke a licence is absent by name. A `POST` here would be
    able to widen what this desk may do without a signature being checked at start-up, which is
    the whole point of `PolicyEngine.narrow_licence` only ever narrowing.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(EDITION_ROUTES) == 1
    assert EDITION_ROUTES <= actual
    # Every `/api/edition/` path there is, so a second one fails here rather than passing
    # because nobody listed it.
    assert {path for path, _ in actual if path.startswith("/api/edition/")} == {
        path for path, _ in EDITION_ROUTES
    }
    assert {verb for path, verb in actual if path == "/api/edition/state"} == {"GET"}
    for path in ("/api/edition/licence", "/api/edition/renew", "/api/edition/state"):
        for verb in ("POST", "PUT", "PATCH", "DELETE"):
            assert (path, verb) not in actual


def test_the_verify_routes_read_and_never_act() -> None:
    """Stage 5.5 adds two read-only routes, and four skills rather than four routes.

    The plan first named `POST /api/verify/unit`, `/check`, `/resolve` and `/seal`. Each of
    them acts on the host — a record entry, a person's signature, a seal — and nothing acts
    except through `DoGateway`. This asserts both halves: the two reads are present, and the
    four that would act are absent by name.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(VERIFY_ROUTES) == 2
    assert VERIFY_ROUTES <= actual
    # Every `/api/verify/` path there is, so a third one added later fails here rather than
    # passing because nobody listed it.
    assert {path for path, _ in actual if path.startswith("/api/verify/")} == {
        path for path, _ in VERIFY_ROUTES
    }
    for path in ("/api/verify/unit", "/api/verify/check", "/api/verify/resolve", "/api/verify/seal"):
        assert (path, "POST") not in actual
    # And no verb at all on any of them: a `PUT /api/verify/seal` would seal just as finally.
    assert not {(path, verb) for path, verb in actual if path == "/api/verify/seal"}


def test_context_is_not_shared_between_apps() -> None:
    """Two apps must not share mutable state; that is the bug module globals cause."""
    from apps.spatial_server.app import create_app

    first = create_app()
    second = create_app()
    assert first.state.context is not second.state.context
    assert first.state.context.scene_store is not second.state.context.scene_store


def test_apps_do_not_share_mutable_state_via_handler_side_effects() -> None:
    """Two apps must not share state even through handler side effects.
    This tests the full isolation guarantee: not just object identity, but that
    mutations in one app's handlers do not affect another app."""
    from fastapi.testclient import TestClient

    from apps.spatial_server.app import create_app

    first = create_app()
    second = create_app()

    # Verify contexts are distinct objects
    assert first.state.context is not second.state.context
    assert first.state.context.world is not second.state.context.world
    assert first.state.context.scene_store is not second.state.context.scene_store
    assert first.state.context.events is not second.state.context.events
    assert first.state.context.scene_intent is not second.state.context.scene_intent

    # Mutate first app's scene intent via handler
    with TestClient(first) as client:
        response = client.post("/api/scene/intent", json={"goal": "Find a cup"})
        assert response.json() == {"goal": "Find a cup"}

    # Verify second app's scene intent is unaffected
    assert first.state.context.scene_intent.goal == "Find a cup"
    assert second.state.context.scene_intent.goal is None


def test_create_app_runs_the_legacy_lifespan() -> None:
    """Dropping the lifespan silently stops the perception loop from starting.

    Asserting on lifespan_context is useless — FastAPI always installs a wrapper.
    The lifespan's observable contract is that it starts the perception loop.
    """
    from fastapi.testclient import TestClient

    from apps.spatial_server.app import create_app

    built = create_app()
    with TestClient(built):
        tasks = built.state.context.pipeline_tasks
        # Two loops, deliberately: the fast interaction loop and the slow perception
        # loop. One task here would mean the split had been undone.
        assert tasks
        assert len(tasks) == 2



def _context_state_names() -> set[str]:
    """Every name that holds server state: dataclass fields plus lazy members."""
    from functools import cached_property

    names = set(ServerContext.__dataclass_fields__)
    names |= {
        name
        for name, value in vars(ServerContext).items()
        if isinstance(value, cached_property)
    }
    return names


def _declares_context(endpoint: Callable[..., object]) -> bool:
    import inspect
    from typing import Annotated, get_args, get_origin

    # eval_str resolves the string annotations that `from __future__ import
    # annotations` leaves behind in the route modules.
    signature = inspect.signature(endpoint, eval_str=True)
    for parameter in signature.parameters.values():
        annotation = parameter.annotation
        if annotation is ServerContext:
            return True
        if get_origin(annotation) is Annotated and get_args(annotation)[0] is ServerContext:
            return True
    return False


def test_every_handler_declares_the_context_dependency() -> None:
    """A handler that reads state without declaring the dependency is reading a
    module global — which is the coupling this task removes."""
    import ast
    import inspect
    import textwrap

    from apps.spatial_server.app import create_app

    state_names = _context_state_names()
    offenders: list[str] = []
    built_routes = create_app().routes
    handler_routes = [
        route
        for route in built_routes
        if getattr(getattr(route, "endpoint", None), "__module__", "").startswith(
            "apps.spatial_server.routes."
        )
    ]
    # The prefix filter would silently exclude a handler registered from outside
    # the routes package, and the count below could not see the omission.
    outsiders = [
        module
        for route in built_routes
        if (module := getattr(getattr(route, "endpoint", None), "__module__", "")).startswith(
            "apps.spatial_server."
        )
        and not module.startswith("apps.spatial_server.routes.")
    ]
    assert outsiders == []
    for route in handler_routes:
        endpoint = getattr(route, "endpoint", None)
        if endpoint is None:
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(endpoint)))
        # "Reads state" means either reading it off the context or reading a bare
        # name that a module global would have provided.
        reads_state = any(
            (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "context"
                and node.attr in state_names
            )
            or (isinstance(node, ast.Name) and node.id in state_names)
            for node in ast.walk(tree)
        )
        if reads_state and not _declares_context(endpoint):
            offenders.append(endpoint.__name__)
    assert offenders == []


def test_main_module_holds_no_mutable_state() -> None:
    """Every global except the logger must have moved onto ServerContext."""
    import inspect

    from apps.spatial_server import main as legacy

    # `settings` is process-wide configuration imported from core.config, not
    # server state; every module in the tree imports it the same way.
    allowed = {"logger", "app", "settings"}
    leaked = sorted(
        name
        for name, value in vars(legacy).items()
        if not name.startswith("_")
        and name not in allowed
        and not inspect.isroutine(value)
        and not inspect.isclass(value)
        and not inspect.ismodule(value)
        # Imported type aliases (Literal unions and the like) are annotations,
        # not state.
        and type(value).__module__ != "typing"
        and not isinstance(value, str | int | float | bool | None.__class__)
    )
    assert leaked == []


def test_context_creation_touches_no_hardware() -> None:
    """create() must not open cameras or load model weights."""
    from functools import cached_property

    context = ServerContext.create()
    lazy_members = {
        name
        for name, value in vars(ServerContext).items()
        if isinstance(value, cached_property)
    }
    for lazy in lazy_members:
        assert lazy not in context.__dict__, f"{lazy} was constructed eagerly"


def test_websocket_route_can_resolve_the_context() -> None:
    """get_context must accept a WebSocket connection, not only an HTTP Request.
    Stage 0's whole transport is a WebSocket; this is not a corner case."""
    from fastapi.testclient import TestClient

    from apps.spatial_server.app import create_app

    with TestClient(create_app()) as client, client.websocket_connect("/ws/events"):
        pass


def test_no_server_file_exceeds_the_line_budget() -> None:
    """Stage 0 exit gate: no file in apps/spatial_server may exceed 400 lines."""
    from pathlib import Path

    server = Path(__file__).parent.parent / "apps" / "spatial_server"
    oversized = {
        str(path.relative_to(server)): len(path.read_text().splitlines())
        for path in sorted(server.rglob("*.py"))
        if len(path.read_text().splitlines()) > 400
    }
    assert oversized == {}


def test_legacy_router_is_gone() -> None:
    """Every route must live in a domain module, not in main.py."""
    from apps.spatial_server import main as legacy

    assert not hasattr(legacy, "legacy_router")


def test_routes_still_match_the_committed_inventory() -> None:
    """The split must not add, remove, or rename a single route."""
    from pathlib import Path

    from apps.spatial_server.app import create_app

    fixture = Path(__file__).parent / "data" / "route_inventory.txt"
    expected = {
        (line.rsplit(" ", 1)[0], line.rsplit(" ", 1)[1])
        for line in fixture.read_text().splitlines()
        if line.strip()
    }
    actual = {
        (getattr(route, "path", ""), method)
        for route in create_app().routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert actual == (
        expected
        | ROUTES_ADDED_AFTER_THE_SPLIT
        | DO_ROUTES
        | LISTEN_ROUTES
        | GUIDANCE_ROUTES
        | VERIFY_ROUTES
        | PROVISION_ROUTES
        | UNDERSTANDING_ROUTES
        | EDITION_ROUTES
        | SHELL_ROUTES
        | CAST_ROUTES
        | AGENT_RUNTIME_ROUTES
        | COMPUTER_ROUTES
        | FUSION_ROUTES
        | PROACTIVE_ROUTES
    )


def test_the_provisioning_routes_are_listed_as_deliberate_growth() -> None:
    """Stage 5.7's two. Named rather than counted, and no third verb among them.

    Above all there is no second principal and no way to remove one: provisioning creates
    the first and is `410 Gone` afterwards, so a route that could revoke or replace one
    would be the admin panel this surface must never become.
    """
    from apps.spatial_server.app import create_app

    built = create_app()
    actual = {
        (getattr(route, "path", ""), method)
        for route in built.routes
        for method in sorted(getattr(route, "methods", None) or ["WS"])
    }
    assert len(PROVISION_ROUTES) == 2
    assert PROVISION_ROUTES <= actual
    assert {path for path, _ in actual if path.startswith("/api/provision/")} == {
        path for path, _ in PROVISION_ROUTES
    }
    assert ("/api/provision/claim", "DELETE") not in actual
    assert ("/api/provision/principals", "POST") not in actual


def test_the_jpeg_polling_surface_route_is_gone() -> None:
    """Stage 0 replaced a 100 ms poll with a pushed, versioned scene."""
    from apps.spatial_server.app import create_app
    client = TestClient(create_app())
    assert client.get("/api/projection/surface").status_code == 404


def test_no_module_imports_the_removed_packages() -> None:
    """The packages are gone; an import of one would be a latent ImportError.

    Note: 'room' here means the top-level package. core.room is live code."""
    pattern = re.compile(r"^\s*(?:from|import)\s+(?:rendering|room|spatial_apps)\b")
    offenders: list[str] = []
    for root in ("core", "apps", "ai", "devices", "providers", "tests"):
        for path in Path(root).rglob("*.py"):
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if pattern.match(line):
                    offenders.append(f"{path}:{number}: {line.strip()}")
    assert offenders == [], "stale imports remain:\n" + "\n".join(offenders)
