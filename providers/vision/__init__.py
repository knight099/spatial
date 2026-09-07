"""The vision adapters this desk can reach.

The Gemini clients are deliberately *not* re-exported here. An edition that ships no
cloud client omits their files, and a package aggregate that imported one would make
every `providers.vision.*` import — the QR scanner, the contour detector — fail on an
offline artefact. `core/editions/manifest.py` asserts that boundary; this is what makes
it satisfiable.
"""

from .base import ObjectDetector, VisionProvider
from .hands import MediaPipeHandDetector
from .qr import QRCodeScanner
from .yolo import YOLOObjectDetector

__all__ = [
    "MediaPipeHandDetector",
    "ObjectDetector",
    "QRCodeScanner",
    "VisionProvider",
    "YOLOObjectDetector",
]
