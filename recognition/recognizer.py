"""
识别编排器 - 整合动作检测、模板匹配、冷却逻辑、TTS 触发
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from config import (
    COMMANDS,
    DTW_CONFIDENCE_THRESHOLD,
    COMMAND_COOLDOWN_MS,
    GLOBAL_COOLDOWN_MS,
    POST_TRIGGER_GRACE_MS,
)
from face.landmarker import FaceLandmarker
from face.mouth_features import extract_frame_features
from detection.movement_detector import MovementDetector
from recognition.template_store import TemplateStore
from recognition.dtw_matcher import DTWMatcher


class Recognizer:
    """
    识别编排器

    管线：帧 → 关键点 → 特征 → 动作检测 → DTW匹配 → 冷却检查 → TTS触发
    """

    def __init__(self,
                 template_store: TemplateStore,
                 dtw_matcher: DTWMatcher,
                 tts_engine=None,
                 audio_output=None,
                 confidence_threshold: float = DTW_CONFIDENCE_THRESHOLD,
                 command_cooldown_ms: int = COMMAND_COOLDOWN_MS,
                 global_cooldown_ms: int = GLOBAL_COOLDOWN_MS,
                 post_trigger_grace_ms: int = POST_TRIGGER_GRACE_MS):
        self._store = template_store
        self._matcher = dtw_matcher
        self._tts = tts_engine
        self._audio = audio_output
        self._threshold = confidence_threshold
        self._cmd_cooldown_ms = command_cooldown_ms
        self._global_cooldown_ms = global_cooldown_ms
        self._grace_ms = post_trigger_grace_ms

        # 加载模板
        self._templates: Dict[str, list] = self._store.load_all_templates()
        if not self._templates:
            print("警告: 没有已校准的模板")

        # 面部关键点检测器
        self._landmarker = FaceLandmarker()

        # 动作检测器
        self._detector = MovementDetector()

        # 冷却追踪
        self._last_command_time: Dict[str, float] = {}
        self._last_any_command_time: float = 0.0
        self._last_trigger_time: float = 0.0

        # 状态
        self._state = "IDLE"
        self._last_command_key: Optional[str] = None
        self._last_confidence: float = 0.0
        self._current_mar: float = 0.0

    def process_frame(self, frame_bgr) -> Optional[str]:
        """
        处理一帧图像

        Returns:
            触发的命令键名，或 None
        """
        # 触发后静默期检查
        now = time.time() * 1000  # 毫秒
        if now - self._last_trigger_time < self._grace_ms:
            self._state = "GRACE"
            return None

        # 提取关键点
        landmarks = self._landmarker.process(frame_bgr)
        if landmarks is None:
            self._state = "NO_FACE"
            return None

        # 提取特征
        features = extract_frame_features(landmarks)
        self._current_mar = features["mar"]

        # 更新状态显示
        detector_state = self._detector.get_state()
        if detector_state == "IDLE":
            self._state = "IDLE"
        elif detector_state in ("ARMED", "RECORDING"):
            self._state = "DETECTING"

        # 送入动作检测器
        sequence = self._detector.process_frame_features(features)
        if sequence is None:
            return None

        # 检测到完整动作，进行匹配
        self._state = "MATCHING"

        # 提取唇形向量序列
        lip_shapes = np.array([f["lip_shape"] for f in sequence])

        # DTW 匹配
        best_key, confidence = self._matcher.match(lip_shapes, self._templates)

        self._last_confidence = confidence

        if best_key is None:
            self._state = "IDLE"
            return None

        # 冷却检查
        if not self._check_cooldown(best_key):
            self._state = "COOLDOWN"
            self._detector.reset()
            return None

        # 触发命令
        self._state = "SPEAKING"
        self._trigger_command(best_key)
        self._last_command_key = best_key
        self._last_trigger_time = time.time() * 1000

        # 重置检测器
        self._detector.reset()

        return best_key

    def _check_cooldown(self, command_key: str) -> bool:
        """检查冷却时间"""
        now = time.time() * 1000  # 毫秒

        # 全局冷却
        if now - self._last_any_command_time < self._global_cooldown_ms:
            return False

        # 命令冷却
        if command_key in self._last_command_time:
            if now - self._last_command_time[command_key] < self._cmd_cooldown_ms:
                return False

        return True

    def _trigger_command(self, command_key: str):
        """触发命令：TTS 合成 + 音频输出"""
        now = time.time() * 1000
        self._last_command_time[command_key] = now
        self._last_any_command_time = now

        cmd_info = COMMANDS.get(command_key, {})
        text = cmd_info.get("text", "")
        display = cmd_info.get("display", "")
        print(f"[识别] {display} ({text}) 置信度: {self._last_confidence:.2f}")

        # TTS 合成
        if self._tts is not None:
            result = self._tts.synthesize(text)
            if result is not None:
                audio_data, sr = result
                # 异步播放
                if self._audio is not None:
                    self._audio.play_async(audio_data, sr)
                else:
                    print("  (无音频输出设备)")
            else:
                print(f"  语音合成失败: {text}")

    def get_status(self) -> dict:
        """获取当前状态（供 UI 使用）"""
        return {
            "state": self._state,
            "last_command": self._last_command_key,
            "last_confidence": self._last_confidence,
            "current_mar": self._current_mar,
            "detector_state": self._detector.get_state(),
            "templates_loaded": len(self._templates),
        }

    def set_templates(self, templates: Dict[str, list]):
        """更新模板（用于热重载）"""
        self._templates = templates

    def reload_templates(self):
        """从磁盘重新加载模板"""
        self._templates = self._store.load_all_templates()
        print(f"已加载 {len(self._templates)} 个命令模板")
