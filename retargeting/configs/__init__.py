"""HU_D04 retargeting config: robot constants, data format, solver switches."""
from .data_type import DEMO_JOINTS_REGISTRY, MotionDataConfig
from .retargeter import (
    FootConfig,
    FootLockConfig,
    ObjectHeightConfig,
    ObjectRotationConfig,
    RetargeterConfig,
    SelfCollisionConfig,
)
from .robot import RobotConfig
