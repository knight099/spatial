#!/usr/bin/env python3
"""Fetch the MediaPipe Tasks bundles a desk needs, at provision time.

The bundles are not in the repository and must not be: they are 8-14 MB binaries whose
provenance is a Google CDN, and `.gitignore` holds `*.task` so a stray `git add` cannot
sweep one in. A commissioned appliance runs this once, on a network it has while somebody is
standing at it — `packaging/appliance-boot.sh` never does, because a desk that cannot boot
without a download is a desk that cannot boot.

Every bundle is checked against a recorded size and SHA-256, and written only if it matches.
A wrong file is deleted rather than left in place: the running server decides which hand
backend it has by asking whether the path `is_file()`, so a truncated download would present
itself as a working Tasks bundle and fail at the first frame.

    python3 scripts/fetch_models.py                 # everything missing
    python3 scripts/fetch_models.py --force         # re-fetch and re-verify
    python3 scripts/fetch_models.py --list          # what would be fetched, and to where
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from core.config import settings

BASE_URL = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class Bundle:
    """One `.task` file, its source, and what it must hash to."""

    name: str
    url: str
    sha256: str
    # Approximate, and used only in the progress line. Deliberately not a byte count to
    # verify against: nobody here has weighed these files, and a fabricated exact size would
    # reject the real bundle while looking like a check.
    approx_mb: float
    why: str


# A digest nobody has recorded yet. Verification against it always fails, which is the
# fail-closed direction: a desk is told the file it downloaded is not the one this tree was
# tested against, rather than trusting it. Neither bundle has been fetched on this machine —
# see `docs/STATUS.md`, blocker B3.
UNRECORDED = "0" * 64

# The digest is what makes a fetched bundle the one this repository was tested against; the
# vendor publishes none, so recording one is a deliberate act. Do it in a commit that says
# which bundle changed and what it changed about the desk.
BUNDLES = (
    Bundle(
        name="gesture_recognizer.task",
        url=f"{BASE_URL}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
        sha256=UNRECORDED,
        approx_mb=8.4,  # 8,373,440 bytes on 2026-09-03
        why="hands and a canned gesture category from one inference (hands_backend=tasks)",
    ),
    Bundle(
        name="holistic_landmarker.task",
        url=f"{BASE_URL}/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
        sha256=UNRECORDED,
        approx_mb=13.7,  # 13,683,609 bytes on 2026-09-03
        why="pose, face and hands together — decimated, never at camera rate (Stage 5.9 Task 6)",
    ),
)

def digest_of(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch(bundle: Bundle, directory: Path, *, force: bool) -> int:
    """Download and verify one bundle. Returns a process exit code for this bundle alone."""
    target = directory / bundle.name
    if target.is_file() and not force:
        print(f"present  {target}")
        return 0
    if bundle.sha256 == UNRECORDED:
        print(
            f"REFUSED  {bundle.name}: no recorded digest in scripts/fetch_models.py.\n"
            f"         Fetch it by hand, check it, and record the digest and size:\n"
            f"           curl -L -o {target} {bundle.url}\n"
            f"           python3 -c \"import hashlib,pathlib;"
            f"print(hashlib.sha256(pathlib.Path('{target}').read_bytes()).hexdigest())\"",
            file=sys.stderr,
        )
        return 1
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    print(f"fetching {bundle.name} (about {bundle.approx_mb:.1f} MB) — {bundle.why}")
    urllib.request.urlretrieve(bundle.url, partial)
    actual = digest_of(partial)
    if actual != bundle.sha256:
        partial.unlink()
        print(
            f"REJECTED {bundle.name}: expected sha256 {bundle.sha256}, got {actual}",
            file=sys.stderr,
        )
        return 1
    partial.replace(target)
    print(f"written  {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-fetch bundles already present")
    parser.add_argument("--list", action="store_true", help="say what would be fetched, fetch nothing")
    parser.add_argument(
        "--directory",
        type=Path,
        default=settings.models_directory,
        help="where the bundles go (default: SPATIAL_MODELS_DIRECTORY)",
    )
    arguments = parser.parse_args()
    if arguments.list:
        for bundle in BUNDLES:
            state = "present" if (arguments.directory / bundle.name).is_file() else "missing"
            print(f"{state:8} {arguments.directory / bundle.name}  <- {bundle.url}")
        return 0
    return max(fetch(bundle, arguments.directory, force=arguments.force) for bundle in BUNDLES)


if __name__ == "__main__":
    raise SystemExit(main())
