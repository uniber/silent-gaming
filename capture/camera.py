"""
线程化摄像头采集 - 后台线程持续读取帧，主线程非阻塞获取最新帧
"""

from __future__ import annotations

import threading
import cv2
import numpy as np

from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS


class ThreadedCamera:
    """在后台线程中持续读取摄像头帧，避免主线程阻塞"""

    def __init__(self, camera_index=CAMERA_INDEX, width=CAMERA_WIDTH,
                 height=CAMERA_HEIGHT, fps=CAMERA_FPS):
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._fps = fps

        # Windows 上使用 DirectShow 后端降低延迟
        self._cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 (index={camera_index})")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        self._lock = threading.Lock()
        self._latest_frame = None
        self._running = True

        # 启动后台读取线程
        self._thread = threading.Thread(target=self._reader_thread, daemon=True)
        self._thread.start()

    def _reader_thread(self):
        """后台线程：持续读取最新帧"""
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._latest_frame = frame

    def get_latest_frame(self) -> np.ndarray | None:
        """非阻塞返回最新帧，如果没有帧则返回 None"""
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def is_open(self) -> bool:
        return self._cap.isOpened()

    def release(self):
        """停止线程并释放摄像头"""
        self._running = False
        self._thread.join(timeout=2.0)
        self._cap.release()
