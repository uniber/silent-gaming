"""
口型动作检测状态机 - 检测嘴部动作的开始和结束

状态流转: IDLE → ARMED → RECORDING → IDLE
使用滞后阈值防止 MAR 在阈值附近抖动
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional

from config import (
    MAR_OPEN_THRESHOLD,
    MAR_CLOSE_THRESHOLD,
    MOVEMENT_MIN_FRAMES,
    MOVEMENT_MAX_FRAMES,
    MOVEMENT_IDLE_TIMEOUT,
    MIN_MAR_PEAKS,
    MIN_LIP_SHAPE_VARIANCE,
)
from detection.sequence_buffer import SequenceBuffer


class MovementDetector:
    """
    口型动作检测状态机

    IDLE:       等待嘴部张开
    ARMED:      检测到嘴部开始张开，等待确认（防止误触）
    RECORDING:  正在录制口型动作序列
    """

    IDLE = "IDLE"
    ARMED = "ARMED"
    RECORDING = "RECORDING"

    def __init__(self,
                 mar_open_threshold=MAR_OPEN_THRESHOLD,
                 mar_close_threshold=MAR_CLOSE_THRESHOLD,
                 min_frames=MOVEMENT_MIN_FRAMES,
                 max_frames=MOVEMENT_MAX_FRAMES,
                 idle_timeout=MOVEMENT_IDLE_TIMEOUT):
        self._mar_open = mar_open_threshold
        self._mar_close = mar_close_threshold
        self._min_frames = min_frames
        self._max_frames = max_frames
        self._idle_timeout = idle_timeout

        self._state = self.IDLE
        self._buffer = SequenceBuffer(max_length=max_frames)
        self._consecutive_low_mar = 0     # 连续低 MAR 帧计数
        self._armed_frame_count = 0        # ARMED 状态下持续张开的帧数

    def process_frame_features(self, features: dict) -> Optional[List[dict]]:
        """
        处理一帧的嘴部特征

        Args:
            features: extract_frame_features() 的输出

        Returns:
            None: 还在检测中，没有完整的动作序列
            List[dict]: 检测到完整的口型动作，返回帧特征序列
        """
        mar = features["mar"]

        if self._state == self.IDLE:
            return self._handle_idle(mar, features)
        elif self._state == self.ARMED:
            return self._handle_armed(mar, features)
        elif self._state == self.RECORDING:
            return self._handle_recording(mar, features)

        return None

    def _handle_idle(self, mar: float, features: dict) -> Optional[List[dict]]:
        """IDLE 状态：等待嘴部张开超过开启阈值"""
        if mar > self._mar_open:
            self._state = self.ARMED
            self._armed_frame_count = 1
            self._buffer.clear()
            self._buffer.append(features)
            self._consecutive_low_mar = 0
        return None

    def _handle_armed(self, mar: float, features: dict) -> Optional[List[dict]]:
        """ARMED 状态：确认嘴部持续张开（过滤短暂误触）"""
        self._buffer.append(features)

        if mar > self._mar_close:
            # 嘴仍然张开
            self._armed_frame_count += 1
            self._consecutive_low_mar = 0

            if self._armed_frame_count >= self._min_frames:
                # 持续张开足够帧数，确认为有效动作
                self._state = self.RECORDING
        else:
            # 嘴闭合了
            self._consecutive_low_mar += 1

            if self._consecutive_low_mar >= self._idle_timeout:
                # 张开时间太短，判为误触，回到 IDLE
                self._reset()
                return None

            # 如果还没达到最少帧数但嘴已经闭合了，
            # 也可能是短促动作，继续缓冲看是否重新张开
            if self._armed_frame_count < self._min_frames:
                # 短暂闭合后可能重新张开，保持 ARMED
                pass

        return None

    def _handle_recording(self, mar: float, features: dict) -> Optional[List[dict]]:
        """RECORDING 状态：录制口型动作，等待嘴部闭合"""
        self._buffer.append(features)

        # 检查是否超过最大帧数
        if len(self._buffer) >= self._max_frames:
            return self._end_recording()

        # 检查嘴部是否闭合
        if mar < self._mar_close:
            self._consecutive_low_mar += 1
            if self._consecutive_low_mar >= self._idle_timeout:
                # 连续多帧低 MAR，动作结束
                return self._end_recording()
        else:
            # 嘴又张开了，重置低 MAR 计数
            self._consecutive_low_mar = 0

        return None

    def _end_recording(self) -> Optional[List[dict]]:
        """结束录制，验证并返回序列"""
        sequence = self._buffer.get_all()

        # 验证动作有效性
        if not self._validate_sequence(sequence):
            self._reset()
            return None

        self._reset()
        return sequence

    def _validate_sequence(self, sequence: List[dict]) -> bool:
        """
        验证序列是否为有效的口型动作（过滤纯张嘴闭嘴）

        检查：
        1. MAR 是否有足够的峰值（至少 MIN_MAR_PEAKS 个）
        2. 唇形向量是否有足够的变化（方差大于阈值）
        """
        if len(sequence) < self._min_frames:
            return False

        # 检查 MAR 峰值
        mar_values = [f["mar"] for f in sequence]
        peaks = self._count_peaks(mar_values)
        if peaks < MIN_MAR_PEAKS:
            return False

        # 检查唇形向量方差
        lip_shapes = np.array([f["lip_shape"] for f in sequence])
        variance = np.mean(np.var(lip_shapes, axis=0))
        if variance < MIN_LIP_SHAPE_VARIANCE:
            return False

        return True

    @staticmethod
    def _count_peaks(values: List[float]) -> int:
        """计算序列中的峰值数（局部最大值）"""
        if len(values) < 3:
            return 0

        peaks = 0
        for i in range(1, len(values) - 1):
            if values[i] > values[i - 1] and values[i] > values[i + 1]:
                peaks += 1
        return peaks

    def _reset(self):
        """重置状态机到 IDLE"""
        self._state = self.IDLE
        self._buffer.clear()
        self._consecutive_low_mar = 0
        self._armed_frame_count = 0

    def reset(self):
        """外部调用的重置方法"""
        self._reset()

    def get_state(self) -> str:
        return self._state
