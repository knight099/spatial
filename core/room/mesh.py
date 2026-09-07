from math import sqrt
from typing import Literal

from pydantic import BaseModel, Field

from core.room.models import RoomModel
from core.world.models import Surface, Vector3


class MeshTriangle(BaseModel):
    vertices: tuple[Vector3, Vector3, Vector3]


class SurfaceMesh(BaseModel):
    surface_id: str
    surface_type: str
    triangles: list[MeshTriangle] = Field(default_factory=list)


class RoomSurfaceMesh(BaseModel):
    """Mesh containing only triangles supplied by semantic surface polygons."""

    room_id: str | None = None
    status: Literal["ready", "unavailable", "too_large"] = "unavailable"
    triangle_count: int = 0
    surface_meshes: list[SurfaceMesh] = Field(default_factory=list)
    unmeshed_surface_ids: list[str] = Field(default_factory=list)


class RoomSurfaceMeshBuilder:
    """Triangulates known surface polygons without reconstructing unseen geometry."""

    def __init__(self, max_triangles: int = 10_000) -> None:
        if max_triangles <= 0:
            raise ValueError("Maximum triangle count must be positive")
        self.max_triangles = max_triangles

    def build(self, room: RoomModel | None, surfaces: list[Surface]) -> RoomSurfaceMesh:
        if room is None:
            return RoomSurfaceMesh()
        surfaces_by_id = {surface.id: surface for surface in surfaces}
        surface_meshes: list[SurfaceMesh] = []
        unmeshed_surface_ids: list[str] = []
        triangle_count = 0
        for surface_id in room.surface_ids:
            surface = surfaces_by_id.get(surface_id)
            if surface is None:
                unmeshed_surface_ids.append(surface_id)
                continue
            triangles = self._triangulate(surface.polygon)
            if not triangles:
                unmeshed_surface_ids.append(surface_id)
                continue
            if triangle_count + len(triangles) > self.max_triangles:
                return RoomSurfaceMesh(
                    room_id=room.id,
                    status="too_large",
                    triangle_count=triangle_count,
                    surface_meshes=surface_meshes,
                    unmeshed_surface_ids=unmeshed_surface_ids + [surface_id],
                )
            surface_meshes.append(
                SurfaceMesh(
                    surface_id=surface.id,
                    surface_type=surface.type,
                    triangles=triangles,
                )
            )
            triangle_count += len(triangles)
        return RoomSurfaceMesh(
            room_id=room.id,
            status="ready" if triangle_count else "unavailable",
            triangle_count=triangle_count,
            surface_meshes=surface_meshes,
            unmeshed_surface_ids=unmeshed_surface_ids,
        )

    def _triangulate(self, polygon: list[Vector3]) -> list[MeshTriangle]:
        if len(polygon) < 3:
            return []
        root = polygon[0]
        return [
            MeshTriangle(vertices=(root, polygon[index], polygon[index + 1]))
            for index in range(1, len(polygon) - 1)
            if self._is_non_degenerate(root, polygon[index], polygon[index + 1])
        ]

    @staticmethod
    def _is_non_degenerate(first: Vector3, second: Vector3, third: Vector3) -> bool:
        first_edge = (second.x - first.x, second.y - first.y, second.z - first.z)
        second_edge = (third.x - first.x, third.y - first.y, third.z - first.z)
        cross = (
            first_edge[1] * second_edge[2] - first_edge[2] * second_edge[1],
            first_edge[2] * second_edge[0] - first_edge[0] * second_edge[2],
            first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0],
        )
        return sqrt(sum(component * component for component in cross)) > 1e-9


class RoomMeshExporter:
    """Exports a known-surface mesh using a deterministic, dependency-free OBJ subset."""

    def to_obj(self, mesh: RoomSurfaceMesh) -> str:
        if mesh.status != "ready":
            raise ValueError("A ready room surface mesh is required for OBJ export")
        lines = ["# Spatial known-surface mesh", f"# room_id: {mesh.room_id or 'unknown'}"]
        vertex_index = 1
        for surface_mesh in mesh.surface_meshes:
            lines.append(f"o {self._object_name(surface_mesh.surface_id)}")
            for triangle in surface_mesh.triangles:
                for vertex in triangle.vertices:
                    lines.append(f"v {vertex.x:.9g} {vertex.y:.9g} {vertex.z:.9g}")
                lines.append(f"f {vertex_index} {vertex_index + 1} {vertex_index + 2}")
                vertex_index += 3
        return "\n".join(lines) + "\n"

    @staticmethod
    def _object_name(surface_id: str) -> str:
        return "".join(character if character.isalnum() or character in "-_." else "_" for character in surface_id)
