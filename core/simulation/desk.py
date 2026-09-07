"""A virtual desk with known geometry.

Its value is the ground truth: because we choose the homographies, we can assert
that auto-calibration recovers them to within a stated millimetre error instead of
merely asserting it produced *a* homography. Every Stage 2 behaviour — drift,
clutter, occlusion, poor lighting — is reproducible here before hardware.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from core.desk_sense.patterns import PatternSequence
from core.geometry.homography import PlanarHomography

BoundsM = tuple[float, float, float, float]
# A rectangle of desk and the albedo image printed on it: a label, or a fiducial marker.
PrintedPatch = tuple[BoundsM, NDArray[np.uint8]]

DESK_ALBEDO = 150
OBJECT_ALBEDO = 60
HAND_ALBEDO = 95
# A matte black fixture, or a body between the camera and the desk: it reflects
# nothing, so the pixels it covers do not modulate when the projector blinks. This is
# what makes a blob genuinely unobservable — a merely *dark* object still modulates,
# which is why `objects` at albedo 60 does not hide a blob from the decoder.
OCCLUDER_ALBEDO = 0

# The projector never lights the desk to zero and never doubles its brightness: a
# real surface reflects ambient light plus the projector's contribution, scaled by
# its own albedo. Reflected light therefore depends on *both*, which is precisely
# why raw differencing confuses projected content with physical objects.
AMBIENT_REFLECTANCE = 0.25
PROJECTED_REFLECTANCE = 0.75


class VirtualDesk:
    def __init__(
        self,
        desk_size_m: tuple[float, float],
        camera_size: tuple[int, int],
        projector_size: tuple[int, int],
        *,
        tilt: float = 0.12,
        ambient: int = 24,
        noise_sigma: float = 3.0,
        seed: int = 11,
        origin_m: tuple[float, float] = (0.0, 0.0),
        rotation_deg: float = 0.0,
        camera_offset_px: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.desk_size_m = desk_size_m
        self.camera_size = camera_size
        self.projector_size = projector_size
        self.tilt = tilt
        self.ambient = ambient
        self.noise_sigma = noise_sigma
        self.seed = seed
        self.origin_m = origin_m
        self.rotation_deg = rotation_deg
        self.camera_offset_px = camera_offset_px

        desk_corners = self._desk_corners()
        self.truth_camera_to_desk = PlanarHomography.from_correspondences(
            self._camera_corners(),
            desk_corners,
            "CAMERA_PIXEL",
            "DESK:virtual",
        )
        # The projector is square to the desk; the camera is not. This is not a
        # convenience — it is the only thing that makes the desk frame recoverable.
        # Auto-calibration sees projector↔camera correspondences and nothing else, so
        # the desk frame it produces is whatever it *defines*: `autocal._to_desk`
        # defines it as projector pixels scaled to the desk's stated size. If the
        # simulation gave the projector its own trapezoid, the recovered frame and
        # the truth frame would differ by that trapezoid's homography and no accuracy
        # assertion against ground truth would mean anything. A keystone-corrected
        # overhead projector is the physical arrangement this models; a projector at
        # an angle is a known limitation, recorded in the Stage 2 carry-forward.
        self.truth_desk_to_projector = PlanarHomography.from_correspondences(
            desk_corners,
            self._projector_corners(projector_size),
            "DESK:virtual",
            "PROJECTOR_PIXEL",
        )

    def _desk_corners(self) -> list[tuple[float, float]]:
        width, height = self.desk_size_m
        raw = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
        angle = np.deg2rad(self.rotation_deg)
        cos, sin = float(np.cos(angle)), float(np.sin(angle))
        return [
            (
                self.origin_m[0] + x * cos - y * sin,
                self.origin_m[1] + x * sin + y * cos,
            )
            for x, y in raw
        ]

    def _camera_corners(self) -> list[tuple[float, float]]:
        """Where the desk's corners land in the camera image.

        `camera_offset_px` nudges them all together, which is a camera that has been
        knocked: the desk and the projector have not moved relative to each other, so
        only the camera→desk homography changes and the stale calibration is now wrong
        by that amount. This is the movement drift detection has to catch. `shift`,
        by contrast, moves the desk *and* the projected rectangle with it — a relabelling
        of the desk frame that leaves camera↔projector agreement intact.
        """
        offset_x, offset_y = self.camera_offset_px
        return [
            (x + offset_x, y + offset_y)
            for x, y in self._perspective_corners(self.camera_size, self.tilt)
        ]

    def move_camera(self, dx_px: float, dy_px: float) -> VirtualDesk:
        return self._respawn(
            camera_offset_px=(
                self.camera_offset_px[0] + dx_px,
                self.camera_offset_px[1] + dy_px,
            )
        )

    @staticmethod
    def _projector_corners(size: tuple[int, int]) -> list[tuple[float, float]]:
        """The full projector rectangle: the projected area *is* the desk."""
        width, height = size
        return [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]

    @staticmethod
    def _perspective_corners(size: tuple[int, int], tilt: float) -> list[tuple[float, float]]:
        """A trapezoid, so the fitted transform is genuinely projective."""
        width, height = size
        inset = width * 0.06
        return [
            (inset + width * tilt * 0.5, inset),
            (width - inset - width * tilt * 0.5, inset),
            (width - inset, height - inset),
            (inset, height - inset),
        ]

    def render_camera(
        self,
        projector_image: NDArray[np.uint8],
        *,
        objects: Sequence[BoundsM] = (),
        hands: Sequence[BoundsM] = (),
        occluders: Sequence[BoundsM] = (),
        printed: Sequence[PrintedPatch] = (),
    ) -> NDArray[np.uint8]:
        camera_width, camera_height = self.camera_size
        surface = np.full((camera_height, camera_width), float(DESK_ALBEDO))

        # Printed first: it is ink on the desk, so a hand or an object covers it.
        self._stamp_printed(surface, printed)
        self._fill_desk_rects(surface, objects, OBJECT_ALBEDO)
        self._fill_desk_rects(surface, hands, HAND_ALBEDO)
        self._fill_desk_rects(surface, occluders, OCCLUDER_ALBEDO)

        projected = self._project_into_camera(projector_image)
        view = self.ambient + surface * (
            AMBIENT_REFLECTANCE + PROJECTED_REFLECTANCE * projected / 255.0
        )

        rng = np.random.default_rng(self.seed)
        if self.noise_sigma:
            view = view + rng.normal(0.0, self.noise_sigma, view.shape)
        rendered: NDArray[np.uint8] = np.clip(view, 0, 255).astype(np.uint8)
        return rendered

    def _stamp_printed(
        self, surface: NDArray[np.float64], printed: Sequence[PrintedPatch]
    ) -> None:
        """Paint a patterned albedo patch — a printed label or fiducial — onto the desk.

        `_fill_desk_rects` can only paint one albedo, so a marker would be a grey square.
        The pattern is what carries a marker's identity, so it has to survive the trapezoid,
        which means warping the image through the same ground-truth homography the rest of
        the render uses rather than a second, kinder one.
        """
        desk_to_camera = self.truth_camera_to_desk.inverse()
        for (x, y, width, height), image in printed:
            rows, columns = image.shape[:2]
            source = np.asarray(
                [(0.0, 0.0), (columns, 0.0), (columns, rows), (0.0, rows)], dtype=np.float32
            )
            target = np.asarray(
                [
                    desk_to_camera.apply(point)
                    for point in (
                        (x, y),
                        (x + width, y),
                        (x + width, y + height),
                        (x, y + height),
                    )
                ],
                dtype=np.float32,
            )
            matrix = cv2.getPerspectiveTransform(source, target)
            warped = cv2.warpPerspective(
                image.astype(np.float64),
                matrix,
                self.camera_size,
                flags=cv2.INTER_NEAREST,
                borderValue=0.0,
            )
            footprint = cv2.warpPerspective(
                np.ones((rows, columns), dtype=np.uint8),
                matrix,
                self.camera_size,
                flags=cv2.INTER_NEAREST,
                borderValue=0,
            )
            covered = np.asarray(footprint, dtype=np.uint8) > 0
            surface[covered] = np.asarray(warped, dtype=np.float64)[covered]

    def _fill_desk_rects(
        self, surface: NDArray[np.float64], rects: Sequence[BoundsM], albedo: int
    ) -> None:
        desk_to_camera = self.truth_camera_to_desk.inverse()
        for x, y, width, height in rects:
            polygon = np.asarray(
                [
                    desk_to_camera.apply(point)
                    for point in (
                        (x, y),
                        (x + width, y),
                        (x + width, y + height),
                        (x, y + height),
                    )
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(surface, [polygon], float(albedo))

    def _project_into_camera(self, projector_image: NDArray[np.uint8]) -> NDArray[np.float64]:
        projector_to_camera = self.truth_desk_to_projector.inverse().then(
            self.truth_camera_to_desk.inverse()
        )
        matrix = np.asarray(projector_to_camera.as_list(), dtype=np.float64)
        warped = cv2.warpPerspective(
            projector_image.astype(np.float64),
            matrix,
            self.camera_size,
            flags=cv2.INTER_LINEAR,
            borderValue=0.0,
        )
        # OpenCV's stubs type the result loosely; the input is float64, so the output is.
        return np.asarray(warped, dtype=np.float64)

    def capture_sequence(
        self,
        sequence: PatternSequence,
        *,
        objects: Sequence[BoundsM] = (),
        hands: Sequence[BoundsM] = (),
        occluders: Sequence[BoundsM] = (),
    ) -> list[NDArray[np.uint8]]:
        return [
            self.render_camera(frame, objects=objects, hands=hands, occluders=occluders)
            for frame in sequence.frames()
        ]

    def shift(self, dx_m: float, dy_m: float, rotation_deg: float = 0.0) -> VirtualDesk:
        return self._respawn(
            origin_m=(self.origin_m[0] + dx_m, self.origin_m[1] + dy_m),
            rotation_deg=self.rotation_deg + rotation_deg,
        )

    def _respawn(
        self,
        *,
        origin_m: tuple[float, float] | None = None,
        rotation_deg: float | None = None,
        camera_offset_px: tuple[float, float] | None = None,
    ) -> VirtualDesk:
        return VirtualDesk(
            self.desk_size_m,
            self.camera_size,
            self.projector_size,
            tilt=self.tilt,
            ambient=self.ambient,
            noise_sigma=self.noise_sigma,
            seed=self.seed,
            origin_m=self.origin_m if origin_m is None else origin_m,
            rotation_deg=self.rotation_deg if rotation_deg is None else rotation_deg,
            camera_offset_px=(
                self.camera_offset_px if camera_offset_px is None else camera_offset_px
            ),
        )
