"""
语音合成引擎 - 使用 edge-tts（微软 Edge 中文语音合成）

支持：
1. edge-tts（在线，微软中文语音，效果好，pip install edge-tts）
2. MeloTTS（离线，pip install melo-tts，Python 3.9+）
3. 预录音频备用（data/fallback_audio/）

所有生成的音频都会缓存到本地 WAV 文件，首次生成后不再需要网络
"""

from __future__ import annotations

import hashlib
import os
import asyncio
from typing import Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile

from config import AUDIO_CACHE_DIR, TTS_SPEED, TTS_SAMPLE_RATE, COMMANDS


class MeloEngine:
    """语音合成封装（edge-tts 优先），带 WAV 文件缓存"""

    # 微软中文女声（晓晓），语音自然度高
    DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"

    def __init__(self, language: str = "ZH", speed: float = TTS_SPEED,
                 cache_dir: str = AUDIO_CACHE_DIR,
                 voice: str = None):
        self._language = language
        self._speed = speed
        self._cache_dir = cache_dir
        self._voice = voice or self.DEFAULT_VOICE
        os.makedirs(self._cache_dir, exist_ok=True)

        self._available = False
        self._init_error = None
        self._engine_type = None  # "edge-tts", "melo-tts", or None

        self._detect_engine()

    def _detect_engine(self):
        """检测可用的 TTS 引擎"""
        # 优先 edge-tts
        try:
            import edge_tts
            self._available = True
            self._engine_type = "edge-tts"
            return
        except ImportError:
            pass

        # 备选 MeloTTS
        try:
            from melo_tts import MeloTTS
            self._available = True
            self._engine_type = "melo-tts"
            return
        except ImportError:
            pass

        self._init_error = (
            "未找到 TTS 引擎。请安装:\n"
            "  pip install edge-tts  (推荐，在线微软语音)\n"
            "或将预录音频放入 data/fallback_audio/"
        )

    @property
    def available(self) -> bool:
        return self._available

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def engine_type(self) -> Optional[str]:
        return self._engine_type

    def synthesize(self, text: str) -> Optional[Tuple[np.ndarray, int]]:
        """
        合成语音

        Args:
            text: 要合成的中文文本

        Returns:
            (audio_data_float32, sample_rate) 或 None（合成失败）
        """
        # 先检查缓存
        cached = self._load_from_cache(text)
        if cached is not None:
            return cached

        # 尝试生成
        if self._engine_type == "edge-tts":
            try:
                audio, sr = self._generate_with_edge_tts(text)
                self._save_to_cache(text, audio, sr)
                return audio, sr
            except Exception as e:
                print(f"edge-tts 合成失败: {e}")

        if self._engine_type == "melo-tts":
            try:
                audio, sr = self._generate_with_melo(text)
                self._save_to_cache(text, audio, sr)
                return audio, sr
            except Exception as e:
                print(f"MeloTTS 合成失败: {e}")

        # 回退到预录音频
        return self._fallback_to_prerecorded(text)

    def _generate_with_edge_tts(self, text: str) -> Tuple[np.ndarray, int]:
        """使用 edge-tts 流式 API 生成语音，直接获取原始 PCM 数据"""
        import edge_tts
        import struct

        # rate 格式: "+0%", "+50%", "-20%" 等
        if self._speed != 1.0:
            rate_pct = int((self._speed - 1.0) * 100)
            rate_str = f"+{rate_pct}%" if rate_pct >= 0 else f"{rate_pct}%"
        else:
            rate_str = "+0%"

        raw_pcm_chunks = []

        async def _generate():
            communicate = edge_tts.Communicate(
                text=text,
                voice=self._voice,
                rate=rate_str,
            )
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    raw_pcm_chunks.append(chunk["data"])

        # 运行异步生成
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, _generate())
                    future.result()
            else:
                loop.run_until_complete(_generate())
        except RuntimeError:
            asyncio.run(_generate())

        if not raw_pcm_chunks:
            raise RuntimeError("edge-tts 未返回音频数据")

        # 合并所有 PCM chunk
        raw_mp3 = b''.join(raw_pcm_chunks)

        # edge-tts stream 返回的是 MP3 格式的二进制数据
        # 尝试用多种方式解码 MP3
        audio, sr = self._decode_mp3_data(raw_mp3)

        return audio, sr

    def _decode_mp3_data(self, mp3_data: bytes) -> Tuple[np.ndarray, int]:
        """解码 MP3 二进制数据为 numpy float32 数组"""

        # 方式1: pydub + ffmpeg
        try:
            from pydub import AudioSegment
            import io
            audio_seg = AudioSegment.from_mp3(io.BytesIO(mp3_data))
            audio_seg = audio_seg.set_frame_rate(24000).set_channels(1)
            samples = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)
            samples = samples / 32767.0
            return samples, audio_seg.frame_rate
        except Exception:
            pass

        # 方式2: ffmpeg 命令行
        import subprocess
        try:
            result = subprocess.run(
                ['ffmpeg', '-y', '-f', 'mp3', '-i', 'pipe:0',
                 '-f', 's16le', '-ar', '24000', '-ac', '1', 'pipe:1'],
                input=mp3_data,
                capture_output=True,
                timeout=10,
            )
            if result.stdout:
                audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32767.0
                return audio, 24000
        except Exception:
            pass

        # 方式3: 保存为临时 MP3 再用 scipy 读取（scipy 不支持 MP3）
        # 方式4: 使用 minimp3 或其他纯 Python MP3 解码器
        try:
            import minimp3
            audio, sr = minimp3.decode(mp3_data)
            if len(audio.shape) > 1:
                audio = audio[:, 0]
            return audio.astype(np.float32) / 32767.0, sr
        except Exception:
            pass

        # 方式5: 最后手段 - 保存 MP3 文件，提示用户安装 ffmpeg
        import tempfile
        fd, temp_mp3 = tempfile.mkstemp(suffix='.mp3')
        os.close(fd)
        try:
            with open(temp_mp3, 'wb') as f:
                f.write(mp3_data)
        except Exception:
            pass

        raise RuntimeError(
            "MP3 解码失败。请安装 ffmpeg:\n"
            "  下载 https://www.gyan.dev/ffmpeg/builds/ 并添加到 PATH\n"
            "  或运行: pip install pydub (还需 ffmpeg)\n"
            f"  临时 MP3 已保存: {temp_mp3}\n"
            "  你可以手动转换后放入 data/fallback_audio/"
        )

    def _generate_with_melo(self, text: str) -> Tuple[np.ndarray, int]:
        """使用 MeloTTS 生成语音（备选）"""
        from melo_tts import MeloTTS as _MeloTTS
        import tempfile

        if not hasattr(self, '_melo_model') or self._melo_model is None:
            self._melo_model = _MeloTTS(language=self._language)

        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            temp_path = f.name

        try:
            self._melo_model.tts_to_file(
                text, speaker_id='ZH',
                language=self._language,
                speed=self._speed,
                output_path=temp_path,
            )
            sr, audio = wavfile.read(temp_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32767.0
            if len(audio.shape) > 1:
                audio = audio[:, 0]
            return audio, sr
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def _cache_key(self, text: str) -> str:
        """生成缓存文件名"""
        h = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"tts_{h}.wav"

    def _load_from_cache(self, text: str) -> Optional[Tuple[np.ndarray, int]]:
        """从缓存加载"""
        cache_path = os.path.join(self._cache_dir, self._cache_key(text))
        if not os.path.exists(cache_path):
            return None

        try:
            sr, audio = wavfile.read(cache_path)
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32767.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483647.0
            if len(audio.shape) > 1:
                audio = audio[:, 0]
            return audio, sr
        except Exception:
            return None

    def _save_to_cache(self, text: str, audio: np.ndarray, sr: int):
        """保存到缓存"""
        cache_path = os.path.join(self._cache_dir, self._cache_key(text))
        audio_int16 = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767).astype(np.int16)
        wavfile.write(cache_path, sr, audio_int16)

    def _fallback_to_prerecorded(self, text: str) -> Optional[Tuple[np.ndarray, int]]:
        """回退到预录音频"""
        from config import FALLBACK_AUDIO_DIR
        for cmd_key, cmd_info in COMMANDS.items():
            if cmd_info["text"] == text:
                wav_path = os.path.join(FALLBACK_AUDIO_DIR, f"{cmd_key}.wav")
                if os.path.exists(wav_path):
                    try:
                        sr, audio = wavfile.read(wav_path)
                        if audio.dtype == np.int16:
                            audio = audio.astype(np.float32) / 32767.0
                        if len(audio.shape) > 1:
                            audio = audio[:, 0]
                        return audio, sr
                    except Exception:
                        pass
        return None

    def preload_all(self, commands: dict = None):
        """
        预生成所有命令的 TTS 音频缓存

        首次运行需要网络（edge-tts），生成后缓存到本地，之后离线可用
        """
        if commands is None:
            commands = COMMANDS

        if not self._available:
            print(f"警告: TTS 引擎不可用 ({self._init_error})")
            return

        total = len(commands)
        print(f"正在预生成 {total} 个命令语音 (引擎: {self._engine_type})...")

        for i, (key, info) in enumerate(commands.items()):
            text = info["text"]
            # 跳过已有缓存
            if self._load_from_cache(text) is not None:
                continue

            print(f"  [{i+1}/{total}] {info['display']} ({text})")
            try:
                self.synthesize(text)
            except Exception as e:
                print(f"  生成失败: {text} - {e}")

        print(f"语音缓存完毕，保存在 {self._cache_dir}")

    def list_voices(self) -> list:
        """列出可用的中文语音（仅 edge-tts）"""
        if self._engine_type != "edge-tts":
            return []

        try:
            import edge_tts
            voices = asyncio.run(edge_tts.list_voices())
            return [v for v in voices if v["Locale"].startswith("zh-CN")]
        except Exception:
            return []
