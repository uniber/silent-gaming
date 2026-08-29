"""
校准流程逻辑 - 管理逐步录制口型命令模板的过程
"""

from __future__ import annotations

from typing import List, Optional, Callable

import numpy as np

from config import COMMANDS, CALIBRATION_REPETITIONS
from face.landmarker import FaceLandmarker
from face.mouth_features import extract_frame_features
from detection.movement_detector import MovementDetector
from recognition.template_store import TemplateStore


class Calibrator:
    """
    校准流程管理器

    流程：逐个命令录制口型模板
    每个命令录制 CALIBRATION_REPETITIONS 次

    状态流转：
    IDLE → (用户按空格) → COUNTDOWN → RECORDING → RECORDED
    RECORDED → (用户按空格) → COUNTDOWN ... (重复录制)
    RECORDED(所有录制完成) → COMMAND_DONE → (用户按空格) → IDLE(下一命令)
    """

    # 校准状态
    STATE_IDLE = "idle"                # 等待用户按空格开始
    STATE_COUNTDOWN = "countdown"      # 倒计时中
    STATE_RECORDING = "recording"      # 正在录制（等待口型动作）
    STATE_RECORDED = "recorded"        # 单次录制完成
    STATE_COMMAND_DONE = "command_done"  # 当前命令全部录制完成
    STATE_COMPLETE = "complete"        # 所有命令校准完毕

    def __init__(self, template_store: TemplateStore,
                 landmarker: FaceLandmarker,
                 repetitions: int = CALIBRATION_REPETITIONS):
        self._store = template_store
        self._landmarker = landmarker
        self._repetitions = repetitions

        # 当前校准命令列表
        self._command_keys: List[str] = []
        self._current_cmd_index: int = 0
        self._current_repetition: int = 0

        # 状态
        self._state = self.STATE_IDLE
        self._countdown_frames: int = 0

        # 动作检测器
        self._detector = MovementDetector()

        # 录制到的序列（当前命令的所有录制）
        self._recordings: List[np.ndarray] = []

        # 上一次录制的结果
        self._last_event: Optional[str] = None

    def start_calibration(self, command_keys: Optional[List[str]] = None):
        """
        开始校准流程

        Args:
            command_keys: 要校准的命令键名列表，None 表示全部命令
        """
        if command_keys is None:
            command_keys = list(COMMANDS.keys())

        self._command_keys = command_keys
        self._current_cmd_index = 0
        self._current_repetition = 0
        self._recordings = []
        self._state = self.STATE_IDLE
        self._last_event = None
        self._detector.reset()

    def advance(self):
        """
        用户确认后推进到下一步（按空格触发）

        根据当前状态决定下一步：
        - IDLE: 开始倒计时录制
        - RECORDED: 开始下一次录制的倒计时
        - COMMAND_DONE: 切换到下一个命令
        - COMPLETE: 无操作
        """
        if self._state == self.STATE_IDLE:
            self._start_countdown()
        elif self._state == self.STATE_RECORDED:
            # 单次录制完成，还有更多次要录
            self._start_countdown()
        elif self._state == self.STATE_COMMAND_DONE:
            # 当前命令全部录制完成，切换到下一命令
            self._go_next_command()

    def _start_countdown(self):
        """开始倒计时"""
        self._state = self.STATE_COUNTDOWN
        self._countdown_frames = 90  # 3秒 @30fps
        self._detector.reset()
        self._last_event = None

    def _go_next_command(self):
        """切换到下一个命令"""
        self._current_cmd_index += 1
        self._current_repetition = 0
        self._recordings = []

        if self._current_cmd_index >= len(self._command_keys):
            self._state = self.STATE_COMPLETE
        else:
            self._state = self.STATE_IDLE
            self._detector.reset()

    def process_frame(self, frame_bgr) -> Optional[str]:
        """
        处理一帧图像，返回状态变化通知

        Returns:
            None: 无状态变化
            "RECORDED": 当前录制完成（还有更多次）
            "COMMAND_COMPLETE": 当前命令的所有录制完成
            "ALL_COMPLETE": 所有命令校准完毕
            "NO_FACE": 未检测到人脸
        """
        if self._state == self.STATE_COMPLETE:
            return None

        # 提取关键点
        landmarks = self._landmarker.process(frame_bgr)
        if landmarks is None:
            return "NO_FACE"

        features = extract_frame_features(landmarks)

        if self._state == self.STATE_COUNTDOWN:
            self._countdown_frames -= 1
            if self._countdown_frames <= 0:
                self._state = self.STATE_RECORDING
                self._detector.reset()
            return None

        elif self._state == self.STATE_RECORDING:
            return self._handle_recording(features)

        return None

    def _handle_recording(self, features: dict) -> Optional[str]:
        """录制中处理"""
        result = self._detector.process_frame_features(features)

        if result is not None:
            # 检测到完整的口型动作
            sequence = np.array([f["lip_shape"] for f in result])
            self._recordings.append(sequence)
            self._current_repetition += 1

            if self._current_repetition >= self._repetitions:
                # 当前命令所有录制完成，保存模板
                self._store.save_template(self.current_command_key, self._recordings)
                self._state = self.STATE_COMMAND_DONE
                self._last_event = "COMMAND_COMPLETE"
                return "COMMAND_COMPLETE"
            else:
                # 单次录制完成
                self._state = self.STATE_RECORDED
                self._last_event = "RECORDED"
                return "RECORDED"

        return None

    def skip_command(self):
        """跳过当前命令"""
        self._go_next_command()

    def retry_recording(self):
        """重录当前次（丢弃最后一次录制）"""
        if self._recordings:
            self._recordings.pop()
            self._current_repetition -= 1
        self._state = self.STATE_IDLE
        self._detector.reset()

    def retry_command(self):
        """重录整个命令（丢弃当前命令所有录制）"""
        self._current_repetition = 0
        self._recordings = []
        self._state = self.STATE_IDLE
        self._detector.reset()

    @property
    def current_command_key(self) -> Optional[str]:
        if self._current_cmd_index < len(self._command_keys):
            return self._command_keys[self._current_cmd_index]
        return None

    @property
    def current_command_text(self) -> str:
        key = self.current_command_key
        if key and key in COMMANDS:
            return COMMANDS[key]["text"]
        return ""

    @property
    def current_command_display(self) -> str:
        key = self.current_command_key
        if key and key in COMMANDS:
            return COMMANDS[key]["display"]
        return ""

    @property
    def current_repetition(self) -> int:
        return self._current_repetition

    @property
    def total_repetitions(self) -> int:
        return self._repetitions

    @property
    def state(self) -> str:
        return self._state

    @property
    def countdown_remaining(self) -> float:
        """倒计时剩余秒数"""
        return max(0.0, self._countdown_frames / 30.0)

    @property
    def progress(self) -> float:
        """总体进度 0.0-1.0"""
        if not self._command_keys:
            return 0.0
        cmd_progress = self._current_cmd_index / len(self._command_keys)
        rep_progress = self._current_repetition / self._repetitions / len(self._command_keys)
        return min(1.0, cmd_progress + rep_progress)

    @property
    def detector_state(self) -> str:
        return self._detector.get_state()

    @property
    def last_event(self) -> Optional[str]:
        return self._last_event
