"""
嘴部特征提取 - 从 MediaPipe 关键点计算 MAR、唇形向量等
"""

import time
import numpy as np

from config import (
    LANDMARK_UPPER_INNER_LIP,
    LANDMARK_LOWER_INNER_LIP,
    LANDMARK_LEFT_CORNER,
    LANDMARK_RIGHT_CORNER,
    UPPER_LIP_INDICES,
    LOWER_LIP_INDICES,
)


def euclidean_distance(p1, p2) -> float:
    """计算两个关键点之间的欧几里得距离"""
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)


def compute_mouth_openness(landmarks) -> float:
    """嘴部张开度：上唇内中心(13) 到下唇内中心(14) 的距离"""
    return euclidean_distance(
        landmarks[LANDMARK_UPPER_INNER_LIP],
        landmarks[LANDMARK_LOWER_INNER_LIP],
    )


def compute_mouth_width(landmarks) -> float:
    """嘴部宽度：左嘴角(61) 到右嘴角(291) 的距离"""
    return euclidean_distance(
        landmarks[LANDMARK_LEFT_CORNER],
        landmarks[LANDMARK_RIGHT_CORNER],
    )


def compute_mar(landmarks) -> float:
    """
    嘴部长宽比 (Mouth Aspect Ratio)
    MAR = openness / width
    闭合时约 0.05-0.15，张开时约 0.3-1.0
    """
    width = compute_mouth_width(landmarks)
    if width < 1e-6:
        return 0.0
    return compute_mouth_openness(landmarks) / width


def compute_lip_shape_vector(landmarks) -> np.ndarray:
    """
    归一化唇形向量

    提取上下唇轮廓关键点的相对坐标，减去嘴中心、除以嘴宽，
    得到尺度不变的唇形描述（约 42 维）

    Returns:
        np.ndarray, shape=(N*2,)，N = len(UPPER_LIP_INDICES) + len(LOWER_LIP_INDICES)
    """
    all_indices = UPPER_LIP_INDICES + LOWER_LIP_INDICES

    # 嘴中心 = 左右嘴角中点
    left_corner = landmarks[LANDMARK_LEFT_CORNER]
    right_corner = landmarks[LANDMARK_RIGHT_CORNER]
    center_x = (left_corner.x + right_corner.x) / 2.0
    center_y = (left_corner.y + right_corner.y) / 2.0

    # 嘴宽（用于归一化）
    width = compute_mouth_width(landmarks)
    if width < 1e-6:
        width = 1e-6

    # 提取每个关键点的归一化相对坐标
    coords = []
    for idx in all_indices:
        lm = landmarks[idx]
        coords.append((lm.x - center_x) / width)
        coords.append((lm.y - center_y) / width)

    return np.array(coords, dtype=np.float32)


def extract_frame_features(landmarks) -> dict:
    """
    从一帧的关键点提取完整的嘴部特征

    Returns:
        dict: {
            "openness": float,      # 嘴部张开度
            "width": float,         # 嘴部宽度
            "mar": float,           # 嘴部长宽比
            "lip_shape": np.ndarray, # 归一化唇形向量
            "timestamp": float,     # 时间戳
        }
    """
    return {
        "openness": compute_mouth_openness(landmarks),
        "width": compute_mouth_width(landmarks),
        "mar": compute_mar(landmarks),
        "lip_shape": compute_lip_shape_vector(landmarks),
        "timestamp": time.time(),
    }
