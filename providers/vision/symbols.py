"""An on-device symbol scanner, implementing `core.verify.scan.SymbolScanner`.

Here rather than in `core/` for the reason every other decoder is here: `providers/vision/`
owns external-service and library-backed vision adapters, and the core package owns the port.
The direction is the same one `apps/spatial_server/do_runtime.PlanarPanelHost` takes to
`core.do.brokers.surface.PanelHost` — the implementation reaches inward to the Protocol, never
the other way round.

Two decisions worth defending:

**QR comes from the `QRCodeScanner` that was already here.** A second `cv2.QRCodeDetector`
would be a second answer to "did this decode", and the reuse map says so in as many words.
`scan_with_corners` was added to that class rather than reimplemented beside it.

**A kind with no decoder installed raises.** DataMatrix, Code 128 and EAN-13 need the `scan`
extra (`pyzbar`, `pylibdmtx`), which the suite runs without. Asking for one of those without
it raises `ScannerUnavailable` naming the extra, because returning `()` would say "there is no
label on this part" — the opposite conclusion about the unit, and a `FAIL` a person would have
to argue with.

Corners come back in desk millimetres, mapped through `PlanarCalibration.camera_to_desk()` —
the same seam `core.guidance.markers.MarkerDetector` uses. There is no second pixel-to-desk
conversion here.
"""

from __future__ import annotations

import importlib.util

import numpy as np

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.do.untrusted import UntrustedSource, UntrustedText
from core.geometry.homography import PlanarHomography
from core.surface.units import point_m_to_mm
from core.verify.evidence import albedo_8bit
from core.verify.models import ScanResult, SymbolKind
from core.verify.scan import ScannerUnavailable, within_quiet_zone
from providers.vision.qr import QRCodeScanner

#: Which extra provides a decoder for each non-QR kind. QR is in OpenCV itself.
EXTRA_FOR_KIND: dict[SymbolKind, tuple[str, str]] = {
    SymbolKind.datamatrix: ("pylibdmtx", "scan"),
    SymbolKind.code128: ("pyzbar", "scan"),
    SymbolKind.ean13: ("pyzbar", "scan"),
}


class OpenCVSymbolScanner:
    """Decodes symbols in a normalized frame's albedo and places them on the desk."""

    name = "opencv-symbols"

    def __init__(self, kinds: tuple[SymbolKind, ...] = (SymbolKind.qr,)) -> None:
        if not kinds:
            raise ValueError("a scanner that looks for no symbol kinds would always be empty")
        for kind in kinds:
            module, extra = EXTRA_FOR_KIND.get(kind, ("", ""))
            if module and importlib.util.find_spec(module) is None:
                raise ScannerUnavailable(
                    f"reading a {kind.value} needs {module}, which is not installed; "
                    f"install the {extra!r} extra. Nothing was scanned — an empty result "
                    f"would read as 'no symbol on this part'."
                )
        self._kinds = kinds
        self._qr = QRCodeScanner()

    def scan(
        self, frame: NormalizedFrame, calibration: PlanarCalibration, now_s: float
    ) -> tuple[ScanResult, ...]:
        """Every symbol read off this frame, with its desk corners.

        The albedo, not the raw camera frame: a symbol under our own projected UI is a symbol
        with a panel printed over it, and `albedo_8bit` is the same image an evidence crop
        shows (spec §4.4).
        """
        image = albedo_8bit(frame)
        shape = (int(image.shape[0]), int(image.shape[1]))
        camera_to_desk = calibration.camera_to_desk()
        results: list[ScanResult] = []
        for kind in self._kinds:
            if kind is not SymbolKind.qr:
                # Only QR is decoded today; the constructor already refused a kind whose
                # decoder is absent, so reaching here means the extra is installed and the
                # adapter for it is the next thing to write.
                raise ScannerUnavailable(
                    f"{self.name} decodes QR codes; {kind.value} has no adapter yet"
                )
            for payload, corners_px in self._qr.scan_with_corners(image):
                quad = tuple(
                    (float(point[0]), float(point[1])) for point in np.asarray(corners_px)
                )
                if len(quad) != 4 or not within_quiet_zone(quad, shape):
                    continue
                results.append(
                    ScanResult(
                        kind=kind,
                        text=UntrustedText(
                            value=payload, source=UntrustedSource.symbol_scan
                        ),
                        corners_mm=self._to_desk(quad, camera_to_desk),
                        read_at_s=now_s,
                    )
                )
        return tuple(results)

    @staticmethod
    def _to_desk(
        quad: tuple[tuple[float, float], ...], camera_to_desk: PlanarHomography
    ) -> tuple[tuple[float, float], ...]:
        return tuple(point_m_to_mm(camera_to_desk.apply(point)) for point in quad)


__all__ = ["EXTRA_FOR_KIND", "OpenCVSymbolScanner"]
