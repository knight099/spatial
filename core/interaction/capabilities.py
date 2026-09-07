from pydantic import BaseModel, ConfigDict


class InteractionCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True)
    planar_pointer: bool = False
    hand_tracking: bool = False
    finger_tracking: bool = False
    true_3d_position: bool = False
    grab: bool = False
    three_d_drag: bool = False
    pinch_scale: bool = False
    two_hand_scale: bool = False
    rotation_3d: bool = False

    @classmethod
    def rgb_only(cls) -> "InteractionCapabilities":
        return cls(planar_pointer=True, hand_tracking=True, finger_tracking=True)

    @classmethod
    def three_d(cls) -> "InteractionCapabilities":
        return cls(
            planar_pointer=True, hand_tracking=True, finger_tracking=True,
            true_3d_position=True, grab=True, three_d_drag=True,
            pinch_scale=True, two_hand_scale=True, rotation_3d=True,
        )
