from typing import Literal

from pydantic import BaseModel, Field


class Node(BaseModel):
    id: str
    kind: Literal["sensor", "processing", "spatial_server"]
    address: str
    capabilities: set[str] = Field(default_factory=set)


class SensorNode(Node):
    kind: Literal["sensor"] = "sensor"


class ProcessingNode(Node):
    kind: Literal["processing"] = "processing"
