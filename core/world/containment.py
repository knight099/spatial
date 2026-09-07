from core.world.scene_graph import SceneGraph


class ContainmentIndex:
    def __init__(self, graph: SceneGraph) -> None:
        self.graph = graph

    def entities_on(self, surface_id: str) -> list[str]:
        return self.graph.children_of(surface_id)

