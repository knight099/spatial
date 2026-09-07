from core.room.point_cloud_fusion import RoomFusedPointCloud


class RoomPointCloudExporter:
    """Exports a ready fused point cloud as deterministic ASCII PLY."""

    def to_ply(self, point_cloud: RoomFusedPointCloud) -> str:
        if point_cloud.status != "ready":
            raise ValueError("A ready fused point cloud is required for PLY export")
        lines = [
            "ply",
            "format ascii 1.0",
            f"comment room_id {point_cloud.room_id or 'unknown'}",
            f"element vertex {len(point_cloud.points)}",
            "property float x",
            "property float y",
            "property float z",
            "end_header",
        ]
        lines.extend(
            f"{point.x:.9g} {point.y:.9g} {point.z:.9g}"
            for point in point_cloud.points
        )
        return "\n".join(lines) + "\n"
