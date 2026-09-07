from enum import StrEnum


class CoordinateFrame(StrEnum):
    world = "WORLD"
    room = "ROOM"
    surface = "SURFACE"
    desk = "DESK"
    camera = "CAMERA"
    projector = "PROJECTOR"
    object = "OBJECT"
    hand = "HAND"

