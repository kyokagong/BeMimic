"""Unitree G1 (29-DoF) canonical constants, joint ordering, tracked bodies, and PD parameters."""

from __future__ import annotations

G1_NUM_JOINTS = 29
G1_NUM_TRACKED_BODIES = 14
G1_ROOT_BODY = "pelvis"
G1_TORSO_BODY = "torso_link"

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

G1_TRACKED_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# Tracked body indices inside G1_TRACKED_BODY_NAMES
IDX_PELVIS = 0
IDX_L_ANKLE = 3
IDX_R_ANKLE = 6
IDX_TORSO = 7
IDX_L_WRIST = 10
IDX_R_WRIST = 13
KEY_END_EFFECTOR_INDICES = (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)

# Canonical Unitree G1 default standing joint positions (rad)
G1_DEFAULT_JOINT_POS: tuple[float, ...] = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,      # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,      # right leg
    0.0, 0.0, 0.0,                              # waist
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,         # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,        # right arm
)

# Official mjlab Unitree G1 29-DoF motor PD gains, effort limits (Nm), and rotor armatures
G1_STIFFNESS: tuple[float, ...] = (
    40.179, 99.098, 40.179, 99.098, 28.501, 28.501,  # left leg
    40.179, 99.098, 40.179, 99.098, 28.501, 28.501,  # right leg
    40.179, 28.501, 28.501,                           # waist (yaw, roll, pitch)
    14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,  # left arm
    14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,  # right arm
)

G1_DAMPING: tuple[float, ...] = (
    2.558, 6.309, 2.558, 6.309, 1.814, 1.814,  # left leg
    2.558, 6.309, 2.558, 6.309, 1.814, 1.814,  # right leg
    2.558, 1.814, 1.814,                        # waist
    0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,  # left arm
    0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,  # right arm
)

G1_EFFORT_LIMIT: tuple[float, ...] = (
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,  # left leg
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,  # right leg
    88.0, 50.0, 50.0,                       # waist
    25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,  # left arm
    25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,  # right arm
)

G1_ARMATURE: tuple[float, ...] = (
    0.0102, 0.0251, 0.0102, 0.0251, 0.0072, 0.0072,
    0.0102, 0.0251, 0.0102, 0.0251, 0.0072, 0.0072,
    0.0102, 0.0072, 0.0072,
    0.0036, 0.0036, 0.0036, 0.0036, 0.0036, 0.0043, 0.0043,
    0.0036, 0.0036, 0.0036, 0.0036, 0.0036, 0.0043, 0.0043,
)

G1_ACTION_SCALE_DEFAULT: tuple[float, ...] = (
    0.547, 0.351, 0.547, 0.351, 0.439, 0.439,
    0.547, 0.351, 0.547, 0.351, 0.439, 0.439,
    0.547, 0.439, 0.439,
    0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
    0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
)

# Depth camera mount on G1 torso (RealSense D435i convention from P-BFM)
G1_CAMERA_OFFSET_IN_TORSO: tuple[float, float, float] = (0.0576, 0.0, 0.4299)
G1_CAMERA_PITCH_RAD: float = 0.8307767  # ~47.6 deg downward pitch to see stairs/obstacles/hands
G1_CAMERA_HFOV_DEG: float = 87.0
G1_CAMERA_VFOV_DEG: float = 58.0
