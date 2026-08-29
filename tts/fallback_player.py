"""
预录音频备用加载器 - 从 data/fallback_audio/ 加载预录 WAV 文件
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile

from config import FALLBACK_AUDIO_DIR, COMMANDS


class FallbackPlayer:
    """从本地目录加载预录音频文件"""

    def __init__(self, fallback_dir: str = FALLBACK_AUDIO_DIR):
        self._dir = fallback_dir
        os.makedirs(self._dir, exist_ok=True)

    def has_audio(self, command_key: str) -> bool:
        """检查某个命令是否有预录音频"""
        wav_path = os.path.join(self._dir, f"{command_key}.wav")
        return os.path.exists(wav_path)

    def load_audio(self, command_key: str) -> Optional[Tuple[np.ndarray, int]]:
        """
        加载命令的预录音频

        Returns:
            (audio_float32, sample_rate) 或 None
        """
        wav_path = os.path.join(self._dir, f"{command_key}.wav")
        if not os.path.exists(wav_path):
            return None

        try:
            sr, audio = wavfile.read(wav_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32767.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483647.0
            # 立体声转单声道
            if len(audio.shape) > 1:
                audio = audio[:, 0]
            return audio, sr
        except Exception:
            return None

    def list_available(self) -> List[str]:
        """列出有预录音频的命令"""
        available = []
        for key in COMMANDS:
            if self.has_audio(key):
                available.append(key)
        return available
