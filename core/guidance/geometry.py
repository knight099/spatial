"""Part geometry: from a mesh (once, at load) to a 2-D outline a projector can draw.

Two honest limits, both of them spec §6's rather than accidents of this implementation.

**A projected outline is a technical drawing, not a hologram.** What is extracted here is a
flat closed polygon in desk millimetres. There is no shading, no perspective and no depth.

**A mesh silhouette is reduced to its convex hull.** Tracing a concave silhouette from an
arbitrary triangle soup is a different and much larger problem, and a hull that is honestly
a hull beats a concave boundary that is wrong in a way nobody can see on a lit bench. A part
whose real outline matters (a bracket with a slot, a C-shaped clamp) needs a vector export
from the customer's CAD, which is spec §17's open question about the source format.

Everything expensive happens once, at load: `PartCatalogue` materialises every outline at
construction, so the loops only ever diff and broadcast.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from core.do.brokers.files import FileBroker, FileHandle
from core.guidance.models import Point

Plane = Literal["xy", "xz", "yz"]

_PLANE_AXES: dict[Plane, tuple[int, int]] = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}

MIN_SIMPLIFY_MM = 1e-6


class CadUnavailable(RuntimeError):
    """The `cad` extra is not installed, so no mesh can be read on this desk.

    Named rather than generic because the fix is a command: `pip install -e '.[cad]'`. A
    desk that was commissioned with pre-extracted outlines never hits this path.
    """


@runtime_checkable
class MeshLike(Protocol):
    """The whole of what outline extraction reads from a mesh.

    A Protocol rather than `trimesh.Trimesh` (or `Any`) so this module has no import-time
    dependency on the extra, and so a customer's own exporter can satisfy it.
    """

    @property
    def vertices(self) -> NDArray[np.float64]: ...


def _perpendicular_distances(
    points: NDArray[np.float64], start: NDArray[np.float64], end: NDArray[np.float64]
) -> NDArray[np.float64]:
    span = end - start
    length = float(np.hypot(*span))
    if length == 0.0:
        return np.linalg.norm(points - start, axis=1).astype(np.float64)
    # Twice the triangle area over the base: the standard point-line distance, vectorised.
    cross = span[0] * (points[:, 1] - start[1]) - span[1] * (points[:, 0] - start[0])
    return np.abs(cross) / length


def _simplify_chain(chain: NDArray[np.float64], tolerance_mm: float) -> list[int]:
    """Douglas-Peucker over an open chain, returning kept indices into `chain`."""
    keep = [0, len(chain) - 1]
    stack = [(0, len(chain) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        inner = chain[first + 1 : last]
        distances = _perpendicular_distances(inner, chain[first], chain[last])
        worst = int(np.argmax(distances))
        if float(distances[worst]) > tolerance_mm:
            index = first + 1 + worst
            keep.append(index)
            stack.append((first, index))
            stack.append((index, last))
    return sorted(keep)


def simplify_polygon(points: Sequence[Point], tolerance_mm: float) -> tuple[Point, ...]:
    """Douglas-Peucker on a closed polygon. Pure; no CAD library involved.

    The ring is split at two extreme vertices before simplifying, because Douglas-Peucker
    needs fixed endpoints and a closed ring has none. Splitting at the diameter — rather
    than treating vertex 0 as both ends — is what stops the closing edge becoming a seam:
    simplified from vertex 0 in one pass, a 400-point circle keeps both of its first two
    neighbours and ends up with one edge a tenth the length of the rest.
    """
    if tolerance_mm <= MIN_SIMPLIFY_MM:
        raise ValueError(f"tolerance_mm must exceed {MIN_SIMPLIFY_MM}, got {tolerance_mm}")
    if len(points) <= 3:
        return tuple(points)
    ring = np.asarray(points, dtype=np.float64)
    far = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    if far == 0:
        return tuple(points)
    first_chain = ring[: far + 1]
    second_chain = np.vstack([ring[far:], ring[:1]])
    kept = [index for index in _simplify_chain(first_chain, tolerance_mm)]
    tail = _simplify_chain(second_chain, tolerance_mm)
    # The tail's last index is the wrapped copy of vertex 0, which the head already has.
    kept.extend(far + index for index in tail if 0 < index < len(second_chain) - 1)
    ordered = sorted(set(kept))
    return tuple((float(ring[index][0]), float(ring[index][1])) for index in ordered)


def _convex_hull(points: NDArray[np.float64]) -> list[Point]:
    """Andrew's monotone chain. Counter-clockwise, no repeated first point."""
    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) <= 2:
        return unique

    def half(sequence: list[Point]) -> list[Point]:
        chain: list[Point] = []
        for point in sequence:
            while len(chain) >= 2:
                (ax, ay), (bx, by) = chain[-2], chain[-1]
                if (bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax) > 0:
                    break
                chain.pop()
            chain.append(point)
        return chain

    lower = half(unique)
    upper = half(list(reversed(unique)))
    return lower[:-1] + upper[:-1]


def outline_from_mesh(
    mesh: MeshLike, *, plane: Plane = "xy", simplify_mm: float = 0.5
) -> tuple[Point, ...]:
    """Project a mesh onto `plane`, hull the projection, simplify, and return millimetres.

    Raises `CadUnavailable` when the vertices cannot be read as an (N, 3) array, which on a
    desk without the `cad` extra is what an absent mesh loader produces.
    """
    try:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
    except (AttributeError, TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise CadUnavailable(f"cannot read mesh vertices; install the 'cad' extra: {exc}") from exc
    if vertices.ndim != 2 or vertices.shape[1] < 3 or len(vertices) < 3:
        raise CadUnavailable(
            f"expected an (N, 3) vertex array with at least 3 rows, got {vertices.shape}"
        )
    first, second = _PLANE_AXES[plane]
    projected = vertices[:, (first, second)]
    hull = _convex_hull(projected)
    if len(hull) < 3:
        raise CadUnavailable("the projected mesh is degenerate on this plane; try another plane")
    return simplify_polygon(hull, simplify_mm)


def import_part_outline(
    broker: FileBroker,
    session_id: str,
    handle: FileHandle,
    *,
    plane: Plane = "xy",
    simplify_mm: float = 0.5,
) -> tuple[Point, ...]:
    """The CAD seam: one exported part file in, one outline out, read through the broker.

    By handle, not by path, for the same reason the procedure loader is: a caller that could
    name a path could name any path. The file type comes from the handle's display name, so
    an operator who exported `.step` gets a STEP reader and not a guess.
    """
    suffix = handle.display_name.rsplit(".", 1)
    if len(suffix) != 2 or not suffix[1]:
        raise CadUnavailable(f"{handle.display_name!r} has no extension, so its format is unknown")
    raw = broker.read(session_id, handle.id)
    mesh = load_mesh(raw, file_type=suffix[1].lower())
    return outline_from_mesh(mesh, plane=plane, simplify_mm=simplify_mm)


def load_mesh(raw: bytes, *, file_type: str) -> MeshLike:  # pragma: no cover - needs the extra
    """The one place `trimesh` is named. Imported inside the function, never at module scope.

    A module-scope import would make `import core.guidance` fail on every desk that was
    commissioned with pre-extracted outlines, which is all of them today.
    """
    import io

    try:
        import trimesh
    except ImportError as exc:
        raise CadUnavailable(
            "reading a mesh needs the 'cad' extra: pip install -e '.[cad]'"
        ) from exc
    loaded = trimesh.load(io.BytesIO(raw), file_type=file_type, force="mesh")
    if not isinstance(loaded, MeshLike):
        raise CadUnavailable(f"{file_type} did not load as a mesh with vertices")
    return loaded
