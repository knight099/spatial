from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike
from pydantic import BaseModel, Field, model_validator

from core.calibration.models import CameraExtrinsics, CameraIntrinsics

# Every array in this module is produced by or handed to OpenCV, so the annotations
# are OpenCV's own `MatLike` rather than a bare `np.ndarray` (two implicit `Any`s,
# which the branch forbids) or a pinned dtype like NDArray[np.uint8] (which cv2's
# stubs do not promise, so it would only buy casts). The aliases carry the intent.
ImageArray = MatLike
CornerArray = MatLike
IdArray = MatLike


class CharucoBoardConfig(BaseModel):
    """Physical dimensions and dictionary used for a printable ChArUco board."""

    squares_x: int = Field(default=5, ge=3)
    squares_y: int = Field(default=7, ge=3)
    square_length_m: float = Field(default=0.04, gt=0)
    marker_length_m: float = Field(default=0.02, gt=0)
    dictionary_name: str = "DICT_4X4_50"

    @model_validator(mode="after")
    def marker_must_fit_inside_square(self) -> "CharucoBoardConfig":
        if self.marker_length_m >= self.square_length_m:
            raise ValueError("ChArUco marker length must be smaller than square length")
        return self


@dataclass(frozen=True)
class CharucoObservation:
    corners: CornerArray
    ids: IdArray

    @property
    def corner_count(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class CharucoFrameAnalysis:
    observation: CharucoObservation | None
    marker_corners: tuple[CornerArray, ...]
    marker_ids: IdArray | None

    @property
    def marker_count(self) -> int:
        return len(self.marker_corners)

    @property
    def corner_count(self) -> int:
        return 0 if self.observation is None else self.observation.corner_count


class CharucoCameraCalibrator:
    """Captures ChArUco observations and estimates RGB camera intrinsics."""

    minimum_observations = 8

    def __init__(self, config: CharucoBoardConfig | None = None) -> None:
        self.config = config or CharucoBoardConfig()
        self._dictionary = self._create_dictionary()
        self._board = cv2.aruco.CharucoBoard(
            (self.config.squares_x, self.config.squares_y),
            self.config.square_length_m,
            self.config.marker_length_m,
            self._dictionary,
        )
        self._detector = cv2.aruco.CharucoDetector(self._board)
        self._observations: list[CharucoObservation] = []

    @property
    def observation_count(self) -> int:
        return len(self._observations)

    def render_board(self, width_px: int = 1200, height_px: int = 1600, margin_px: int = 40) -> ImageArray:
        if width_px <= 0 or height_px <= 0 or margin_px < 0:
            raise ValueError("Board image dimensions and margin must be non-negative")
        return self._board.generateImage((width_px, height_px), marginSize=margin_px)

    def detect(self, frame: ImageArray) -> CharucoObservation | None:
        return self.analyze(frame).observation

    def analyze(self, frame: ImageArray) -> CharucoFrameAnalysis:
        grayscale = self._grayscale(frame)
        corners, ids, marker_corners, marker_ids = self._detector.detectBoard(grayscale)
        observation = None if corners is None or ids is None or len(ids) < 4 else CharucoObservation(corners=corners, ids=ids)
        return CharucoFrameAnalysis(
            observation=observation,
            marker_corners=() if marker_corners is None else tuple(marker_corners),
            marker_ids=marker_ids,
        )

    def add_frame(self, frame: ImageArray) -> CharucoObservation:
        analysis = self.analyze(frame)
        observation = analysis.observation
        if observation is None:
            raise ValueError(
                f"No usable ChArUco board detected: {analysis.marker_count} markers and "
                f"{analysis.corner_count} corners found; at least four corners are required"
            )
        if any(self._is_duplicate(observation, existing) for existing in self._observations):
            raise ValueError("Duplicate ChArUco view rejected; move the board before capturing again")
        self._observations.append(observation)
        return observation

    def annotate(self, frame: ImageArray) -> tuple[ImageArray, CharucoFrameAnalysis]:
        analysis = self.analyze(frame)
        annotated = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if analysis.marker_corners:
            cv2.aruco.drawDetectedMarkers(annotated, list(analysis.marker_corners), analysis.marker_ids)
        if analysis.observation is not None:
            for point in analysis.observation.corners.reshape(-1, 2):
                cv2.circle(annotated, tuple(int(value) for value in point), 5, (0, 200, 255), -1)
        status = f"ChArUco: {analysis.marker_count} markers | {analysis.corner_count} corners (need 4)"
        color = (80, 220, 80) if analysis.observation is not None else (60, 80, 230)
        cv2.putText(annotated, status, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return annotated, analysis

    def estimate_intrinsics(self, camera_id: str, image_size: tuple[int, int]) -> CameraIntrinsics:
        if len(self._observations) < self.minimum_observations:
            raise ValueError(
                f"At least {self.minimum_observations} distinct ChArUco board observations are required"
            )
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("Image size must contain positive width and height")

        object_points: list[CornerArray] = []
        image_points: list[CornerArray] = []
        board_corners = np.asarray(self._board.getChessboardCorners(), dtype=float)
        for observation in self._observations:
            corner_ids = np.asarray(observation.ids, dtype=int).reshape(-1)
            board_points = np.asarray(
                [board_corners[int(corner_id)] for corner_id in corner_ids],
                dtype=np.float32,
            )
            frame_points = observation.corners.reshape(-1, 2)
            if len(board_points) >= 4:
                object_points.append(board_points)
                image_points.append(frame_points)
        if len(object_points) < self.minimum_observations:
            raise ValueError(
                f"At least {self.minimum_observations} observations with four board corners are required"
            )

        reprojection_error, matrix, distortion, _, _ = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
        )
        matrix_values = np.asarray(matrix, dtype=float)
        distortion_values = np.asarray(distortion, dtype=float).reshape(-1)
        return CameraIntrinsics(
            camera_id=camera_id,
            image_size=image_size,
            matrix=[
                [float(matrix_values[row_index, column_index]) for column_index in range(3)]
                for row_index in range(3)
            ],
            distortion_coefficients=[
                float(distortion_values[index])
                for index in range(distortion_values.size)
            ],
            reprojection_error_px=float(reprojection_error),
        )

    def estimate_extrinsics(
        self,
        camera_id: str,
        frame: ImageArray,
        intrinsics: CameraIntrinsics,
        world_frame: str = "CHARUCO_BOARD",
    ) -> CameraExtrinsics:
        observation = self.detect(frame)
        if observation is None:
            raise ValueError("At least four ChArUco corners are required to estimate camera extrinsics")
        return self.estimate_extrinsics_from_observation(camera_id, observation, intrinsics, world_frame)

    def estimate_extrinsics_from_observation(
        self,
        camera_id: str,
        observation: CharucoObservation,
        intrinsics: CameraIntrinsics,
        world_frame: str = "CHARUCO_BOARD",
    ) -> CameraExtrinsics:
        if intrinsics.camera_id != camera_id:
            raise ValueError("Camera intrinsics belong to a different camera")
        corner_ids = np.asarray(observation.ids, dtype=int).reshape(-1)
        if len(corner_ids) < 4:
            raise ValueError("At least four ChArUco corners are required to estimate camera extrinsics")
        board_corners = np.asarray(self._board.getChessboardCorners(), dtype=np.float32)
        object_points = np.asarray([board_corners[int(corner_id)] for corner_id in corner_ids], dtype=np.float32)
        image_points = observation.corners.reshape(-1, 2).astype(np.float32)
        matrix = np.asarray(intrinsics.matrix, dtype=float)
        distortion = np.asarray(intrinsics.distortion_coefficients, dtype=float)
        solve_method = cv2.SOLVEPNP_ITERATIVE if len(corner_ids) >= 6 else cv2.SOLVEPNP_SQPNP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            matrix,
            distortion,
            flags=solve_method,
        )
        if not success:
            raise ValueError("OpenCV could not estimate the ChArUco board pose")
        rotation, _ = cv2.Rodrigues(rotation_vector)
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation
        world_to_camera[:3, 3] = translation_vector.reshape(3)
        projected, _ = cv2.projectPoints(object_points, rotation_vector, translation_vector, matrix, distortion)
        reprojection_error = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
        camera_to_world = np.linalg.inv(world_to_camera)
        return CameraExtrinsics(
            camera_id=camera_id,
            world_frame=world_frame,
            camera_to_world_matrix=[
                [float(camera_to_world[row_index, column_index]) for column_index in range(4)]
                for row_index in range(4)
            ],
            reprojection_error_px=reprojection_error,
        )

    def _create_dictionary(self) -> cv2.aruco.Dictionary:
        dictionary_id = getattr(cv2.aruco, self.config.dictionary_name, None)
        if not isinstance(dictionary_id, int):
            raise TypeError(f"Unknown OpenCV ArUco dictionary: {self.config.dictionary_name}")
        return cv2.aruco.getPredefinedDictionary(dictionary_id)

    @staticmethod
    def _is_duplicate(first: CharucoObservation, second: CharucoObservation) -> bool:
        first_points = {
            int(corner_id): point
            for corner_id, point in zip(first.ids.reshape(-1), first.corners.reshape(-1, 2), strict=True)
        }
        second_points = {
            int(corner_id): point
            for corner_id, point in zip(second.ids.reshape(-1), second.corners.reshape(-1, 2), strict=True)
        }
        common_ids = first_points.keys() & second_points.keys()
        if len(common_ids) < 4:
            return False
        distances = [
            float(np.linalg.norm(first_points[corner_id] - second_points[corner_id]))
            for corner_id in common_ids
        ]
        return float(np.median(distances)) < 2.0

    @staticmethod
    def _grayscale(frame: ImageArray) -> ImageArray:
        if frame.ndim == 2:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raise ValueError("ChArUco calibration requires a grayscale or BGR RGB-camera frame")
