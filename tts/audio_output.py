"""
音频输出 - 通过 sounddevice 将音频流发送到虚拟音频线缆

使用 sounddevice 替代 PyAudio（更容易在 Windows 上安装）
"""

from __future__ import annotations

import threading
import numpy as np
from typing import Optional

from config import TTS_SAMPLE_RATE, AUDIO_BUFFER_SIZE

try:
    import sounddevice as sd
    HAS_SD = True
except ImportError:
    HAS_SD = False

# 虚拟线缆关键词（匹配多种命名格式）
CABLE_KEYWORDS = ["CABLE Input", "VB-Audio Virtual"]


class AudioOutput:
    """通过 sounddevice 将音频输出到 VB-Audio 虚拟线缆"""

    def __init__(self, sample_rate: int = TTS_SAMPLE_RATE,
                 channels: int = 1,
                 buffer_size: int = AUDIO_BUFFER_SIZE):
        self._sample_rate = sample_rate
        self._channels = channels
        self._buffer_size = buffer_size

        self._device_index = None
        self._device_name = ""
        self._available = False
        self._using_cable = False
        self._init_error = None

        self._init()

    def _init(self):
        """查找虚拟线缆设备"""
        if not HAS_SD:
            self._init_error = "sounddevice 未安装，请运行: pip install sounddevice"
            return

        try:
            # 查找 CABLE Input 设备
            cable_idx = self._find_cable_device()

            if cable_idx is not None:
                self._device_index = cable_idx
                dev_info = sd.query_devices(cable_idx)
                self._device_name = dev_info['name']
                self._using_cable = True
                self._available = True
            else:
                # 回退到默认输出设备
                try:
                    default_dev = sd.query_devices(sd.default.device[1])
                    self._device_index = sd.default.device[1]
                    self._device_name = default_dev['name']
                    self._available = True
                    self._using_cable = False
                    self._init_error = (
                        f"未找到虚拟线缆，使用默认输出: {self._device_name}\n"
                        f"提示: 请确保已安装 VB-Audio Virtual Cable"
                    )
                except Exception:
                    self._init_error = "未找到任何音频输出设备"

        except Exception as e:
            self._init_error = f"音频初始化失败: {e}"

    def _find_cable_device(self) -> Optional[int]:
        """查找虚拟线缆输出设备索引，优先选择 CABLE Input"""
        devices = sd.query_devices()

        # 第一优先：名字包含 "CABLE Input" 的输出设备
        for i, dev in enumerate(devices):
            if dev['max_output_channels'] > 0:
                name = dev['name'].lower()
                if "cable input" in name:
                    return i

        # 第二优先：名字包含 "CABLE" + "Input" 的输出设备
        for i, dev in enumerate(devices):
            if dev['max_output_channels'] > 0:
                name = dev['name'].lower()
                if "cable" in name and "input" in name:
                    return i

        # 第三优先：名字包含 "VB-Audio" 且是输出设备
        for i, dev in enumerate(devices):
            if dev['max_output_channels'] > 0:
                name = dev['name'].lower()
                if "vb-audio" in name and "cable" in name:
                    return i

        # 第四优先：任何包含 "CABLE" 的输出设备
        for i, dev in enumerate(devices):
            if dev['max_output_channels'] > 0:
                name = dev['name'].lower()
                if "cable" in name and "in" in name:
                    return i

        return None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def using_virtual_cable(self) -> bool:
        return self._using_cable

    def play(self, audio_data: np.ndarray, sample_rate: int):
        """
        同步播放音频到输出设备

        Args:
            audio_data: float32 音频数据（单声道）
            sample_rate: 音频采样率
        """
        if not self._available:
            return

        try:
            processed = self._prepare_audio(audio_data, sample_rate)
            if processed is None:
                return

            audio_out, out_sr = processed

            sd.play(audio_out, samplerate=out_sr,
                    device=self._device_index,
                    blocksize=self._buffer_size)
            sd.wait()  # 等待播放完成

        except Exception as e:
            print(f"音频播放失败: {e}")

    def play_async(self, audio_data: np.ndarray, sample_rate: int):
        """
        异步播放音频（在后台线程中，不阻塞主循环）

        Args:
            audio_data: float32 音频数据（单声道）
            sample_rate: 音频采样率
        """
        thread = threading.Thread(
            target=self.play,
            args=(audio_data.copy(), sample_rate),
            daemon=True,
        )
        thread.start()

    def _prepare_audio(self, audio_data: np.ndarray,
                       sample_rate: int) -> Optional[tuple]:
        """
        准备音频数据：重采样 + 格式转换

        Returns:
            (audio_float32_2d, output_sample_rate) 或 None
            sounddevice 需要 shape=(frames, channels) 的 float32 数组
        """
        if len(audio_data) == 0:
            return None

        audio = audio_data.copy()

        # 重采样（如果需要）
        if sample_rate != self._sample_rate:
            try:
                from scipy.signal import resample
                num_samples = int(len(audio) * self._sample_rate / sample_rate)
                audio = resample(audio, num_samples).astype(np.float32)
            except ImportError:
                pass
            out_sr = self._sample_rate
        else:
            out_sr = sample_rate

        # 确保是 1D
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        # clip
        audio = np.clip(audio, -1.0, 1.0)

        # sounddevice 需要 shape=(frames, channels)
        audio_out = audio.reshape(-1, 1)

        return audio_out, out_sr

    def close(self):
        """释放资源"""
        try:
            sd.stop()
        except Exception:
            pass
