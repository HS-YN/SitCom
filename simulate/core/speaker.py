import magnum as mn
import numpy as np
import quaternion
from munch import Munch

from simulate.constants import HATS_TORSO_OFFSET, MOUTH_OFFSET


class Speaker:
    def __init__(self, translation, yaw):
        self.translation = translation
        self.torso = quaternion.from_rotation_vector([0, np.deg2rad(yaw), 0])
        self.yaw = yaw
        self.head = quaternion.from_rotation_vector([0, np.deg2rad(yaw), 0])
        self.torso_id = None
        self.head_id = None

    def get_hats(self):
        h_torso = self.torso * quaternion.from_rotation_vector([0, np.pi, 0])
        h_head = self.head * quaternion.from_rotation_vector([0, np.pi, 0])
        return Munch(
            {
                "position": self.translation,
                "torso": Munch(
                    {
                        "T": self.translation - np.array(HATS_TORSO_OFFSET),
                        "R": mn.Quaternion.rotation(
                            mn.Deg(np.rad2deg(h_torso.angle())),
                            mn.Vector3(
                                quaternion.as_rotation_vector(h_torso) / h_torso.angle()
                                if h_torso.angle() != 0
                                else [0, 1, 0]
                            ),
                        ),
                    }
                ),
                "head": Munch(
                    {
                        "T": self.translation,
                        "R": mn.Quaternion.rotation(
                            mn.Deg(np.rad2deg(h_head.angle())),
                            mn.Vector3(
                                quaternion.as_rotation_vector(h_head) / h_head.angle()
                                if h_head.angle() != 0
                                else [0, 1, 0]
                            ),
                        ),
                    }
                ),
                "mouth": self.get_mouth(is_hats=True),
            }
        )

    def get_mouth(self, is_hats=True):
        if is_hats:
            return self.translation + quaternion.rotate_vectors(
                self.head * quaternion.from_rotation_vector([0, np.pi / 2, 0]),
                np.array(MOUTH_OFFSET),
            )
        else:
            return self.translation + quaternion.rotate_vectors(
                self.head, np.array(MOUTH_OFFSET)
            )

    def set_head_with_quaternion(self, rotation):
        self.head = rotation

    def get_rotation(self, target):
        direction = target - self.translation

        yaw = np.arctan2(direction[0], direction[2])
        pitch = np.arctan2(direction[1], np.linalg.norm(direction[[0, 2]]))
        q_yaw = quaternion.from_rotation_vector([0, yaw, 0])
        q_pitch = quaternion.from_rotation_vector([pitch, 0, 0])
        return q_yaw * q_pitch

    def set_head_with_direction(self, target):
        self.head = self.get_rotation(target)
