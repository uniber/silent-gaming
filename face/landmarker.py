"""
MediaPipe Face Mesh 封装 - 提取面部 478 个关键点
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np


class FaceLandmarker:
    """MediaPipe Face Mesh 封装，提取面部关键点"""

    def __init__(self, static_image_mode=False, max_num_faces=1,
                 refine_landmarks=True, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> list | None:
        """
        处理一帧图像，返回第一个脸的 478 个关键点列表，或 None

        Args:
            frame_bgr: OpenCV BGR 格式图像

        Returns:
            关键点列表（每个元素有 .x, .y, .z 属性），或 None（未检测到人脸）
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if results.multi_face_landmarks and len(results.multi_face_landmarks) > 0:
            return results.multi_face_landmarks[0].landmark
        return None

    def release(self):
        self._face_mesh.close()
