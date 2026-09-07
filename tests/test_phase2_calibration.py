from datetime import UTC, datetime

import cv2
import numpy as np
import pytest

from core.calibration.charuco import CharucoCameraCalibrator, CharucoObservation
from core.calibration.models import CameraIntrinsics, PlanarCalibration
from core.calibration.persistence import (
    CameraExtrinsicsRepository,
    CameraIntrinsicsRepository,
    PlanarCalibrationRepository,
)
from core.calibration.planar import PlanarCalibrationService
from core.geometry.homography import PlanarHomography

CAMERA_POINTS = [(100.0, 100.0), (500.0, 100.0), (500.0, 300.0), (100.0, 300.0)]
DESK_POINTS = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)]
PROJECTOR_POINTS = [(200.0, 120.0), (1200.0, 120.0), (1200.0, 620.0), (200.0, 620.0)]


def test_planar_homography_maps_camera_points_to_desk_coordinates():
    homography = PlanarHomography.from_correspondences(
        CAMERA_POINTS,
        DESK_POINTS,
        "CAMERA_PIXEL",
        "DESK:desk-1",
    )

    assert homography.apply((300.0, 200.0)) == pytest.approx((0.5, 0.25))
    assert homography.reprojection_error(CAMERA_POINTS, DESK_POINTS) == pytest.approx(0.0)


def test_apply_many_agrees_with_apply_point_by_point():
    """The batch form exists for pixel-count inputs, so it must not be a second answer.

    The camera corners here are a trapezoid rather than `CAMERA_POINTS`' rectangle, so the
    fitted matrix has a non-trivial third row: without the per-point perspective divide the
    two forms disagree. A rectangle-to-rectangle fit is affine and would hide that.
    """
    slanted = [(100.0, 100.0), (500.0, 140.0), (520.0, 300.0), (80.0, 260.0)]
    homography = PlanarHomography.from_correspondences(
        slanted,
        DESK_POINTS,
        "CAMERA_PIXEL",
        "DESK:desk-1",
    )
    points = [(0.0, 0.0), (300.0, 200.0), (599.0, 1.0), (123.0, 456.0)]

    batch = homography.apply_many(np.asarray(points, dtype=float))

    assert batch.shape == (4, 2)
    for point, mapped in zip(points, batch, strict=True):
        assert tuple(mapped) == pytest.approx(homography.apply(point), abs=1e-12)
    # And the mapping really varies across the batch, so a broadcast constant would fail.
    assert bool((batch.min(axis=0) < batch.max(axis=0)).all())
    # The perspective really is in play: a matrix whose third row were (0, 0, 1) would make
    # the divide a no-op and the probe for dropping it unobservable.
    assert abs(homography.matrix[2, 0]) + abs(homography.matrix[2, 1]) > 1e-6


def test_apply_many_rejects_anything_that_is_not_a_list_of_points():
    homography = PlanarHomography.from_correspondences(
        CAMERA_POINTS,
        DESK_POINTS,
        "CAMERA_PIXEL",
        "DESK:desk-1",
    )
    for bad in (np.zeros((4,)), np.zeros((4, 3)), np.zeros((2, 2, 2))):
        with pytest.raises(ValueError, match=r"\(N, 2\)"):
            homography.apply_many(bad)


def test_planar_calibration_projects_camera_pixels_through_desk_coordinates(tmp_path):
    calibration = PlanarCalibrationService().create(
        calibration_id="desk-1-camera-1-projector-1",
        camera_id="camera-1",
        desk_id="desk-1",
        projector_id="projector-1",
        camera_points=CAMERA_POINTS,
        desk_points=DESK_POINTS,
        projector_points=PROJECTOR_POINTS,
        created_at=datetime(2026, 8, 31, tzinfo=UTC),
    )

    assert calibration.camera_pixel_to_projector_pixel((300.0, 200.0)) == pytest.approx((700.0, 370.0))
    assert calibration.camera_to_desk_error == pytest.approx(0.0, abs=1e-9)
    assert calibration.desk_to_projector_error_px == pytest.approx(0.0, abs=1e-9)
    assert calibration.metadata["desk_bounds_m"] == {
        "min_x": 0.0,
        "min_y": 0.0,
        "max_x": 1.0,
        "max_y": 0.5,
    }

    repository = PlanarCalibrationRepository(tmp_path)
    repository.save(calibration)
    assert repository.load(calibration.id) == calibration

    intrinsics_repository = CameraIntrinsicsRepository(tmp_path)
    intrinsics_repository.save(
        CameraIntrinsics(
            camera_id="camera-1",
            image_size=(900, 1200),
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            reprojection_error_px=0.0,
        )
    )
    assert intrinsics_repository.load("camera-1").camera_id == "camera-1"
    assert intrinsics_repository.load_optional("missing-camera") is None


def test_planar_homography_rejects_collinear_correspondences():
    with pytest.raises(ValueError, match="collinear"):
        PlanarHomography.from_correspondences(
            [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)],
            DESK_POINTS,
            "CAMERA_PIXEL",
            "DESK:desk-1",
        )


def test_planar_homography_rejects_an_outlier_with_ransac():
    camera_points = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (50.0, 50.0)]
    desk_points = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (9.0, 9.0)]

    homography = PlanarHomography.from_correspondences(
        camera_points,
        desk_points,
        "CAMERA_PIXEL",
        "DESK:desk-1",
        inlier_threshold=0.01,
    )

    assert homography.inlier_count == 4
    assert homography.apply((25.0, 75.0)) == pytest.approx((0.25, 0.75), abs=1e-6)


def test_calibration_models_reject_singular_matrices():
    with pytest.raises(ValueError, match="invertible"):
        PlanarCalibration(
            id="invalid",
            camera_id="camera-1",
            desk_id="desk-1",
            projector_id="projector-1",
            camera_to_desk_matrix=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            desk_to_projector_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            camera_to_desk_error=0.0,
            desk_to_projector_error_px=0.0,
        )

    with pytest.raises(ValueError, match="invertible"):
        CameraIntrinsics(
            camera_id="camera-1",
            image_size=(900, 1200),
            matrix=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            reprojection_error_px=0.0,
        )


def test_charuco_calibrator_detects_generated_board_and_estimates_intrinsics():
    calibrator = CharucoCameraCalibrator()
    board = calibrator.render_board(900, 1200)
    source_corners = np.array([[0, 0], [899, 0], [899, 1199], [0, 1199]], dtype=np.float32)
    perspective_corners = []
    for index in range(CharucoCameraCalibrator.minimum_observations):
        offset = 14 * index
        perspective_corners.append(
            np.array(
                [
                    [45 + offset, 35 + index],
                    [845 - index, 50 + offset],
                    [865 - offset, 1140 - index],
                    [35 + index, 1160 - offset],
                ],
                dtype=np.float32
            )
        )

    for destination_corners in perspective_corners:
        transform = cv2.getPerspectiveTransform(source_corners, destination_corners)
        frame = cv2.warpPerspective(board, transform, (900, 1200))
        observation = calibrator.add_frame(frame)
        assert observation.corner_count >= 4

    intrinsics = calibrator.estimate_intrinsics("camera-1", (900, 1200))
    assert intrinsics.camera_id == "camera-1"
    assert intrinsics.image_size == (900, 1200)
    assert len(intrinsics.matrix) == 3
    assert intrinsics.reprojection_error_px >= 0

    annotated, analysis = calibrator.annotate(board)
    assert annotated.shape == (1200, 900, 3)
    assert analysis.marker_count > 0
    assert analysis.corner_count >= 4


def test_charuco_calibrator_rejects_duplicate_views():
    calibrator = CharucoCameraCalibrator()
    board = calibrator.render_board(900, 1200)

    calibrator.add_frame(board)

    with pytest.raises(ValueError, match="Duplicate"):
        calibrator.add_frame(board)


def test_charuco_pose_estimation_returns_camera_to_board_extrinsics(tmp_path):
    calibrator = CharucoCameraCalibrator()
    intrinsics = CameraIntrinsics(
        camera_id="camera-1",
        image_size=(640, 480),
        matrix=[[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
        reprojection_error_px=0.0,
    )
    ids = np.array([0, 1, 2, 4, 5, 6], dtype=np.int32).reshape(-1, 1)
    corners = np.asarray(calibrator._board.getChessboardCorners(), dtype=np.float32)[ids.reshape(-1)]
    image_points, _ = cv2.projectPoints(
        corners,
        np.zeros((3, 1), dtype=float),
        np.array([[0.0], [0.0], [1.0]], dtype=float),
        np.asarray(intrinsics.matrix, dtype=float),
        None,
    )
    extrinsics = calibrator.estimate_extrinsics_from_observation(
        "camera-1",
        CharucoObservation(corners=image_points.astype(np.float32), ids=ids),
        intrinsics,
    )

    assert np.allclose(np.asarray(extrinsics.camera_to_world_matrix)[:3, :3], np.eye(3), atol=1e-5)
    assert np.asarray(extrinsics.camera_to_world_matrix)[:3, 3] == pytest.approx([0.0, 0.0, -1.0], abs=1e-5)
    assert extrinsics.reprojection_error_px == pytest.approx(0.0, abs=1e-4)

    repository = CameraExtrinsicsRepository(tmp_path)
    repository.save(extrinsics)
    assert repository.load("camera-1") == extrinsics
