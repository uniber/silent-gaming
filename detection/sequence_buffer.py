"""
帧序列环形缓冲区 - 用于积累口型动作的帧特征
"""

from collections import deque
from typing import List, Optional


class SequenceBuffer:
    """固定长度的帧特征缓冲区，满了之后自动丢弃最早的帧"""

    def __init__(self, max_length=60):
        self._buffer = deque(maxlen=max_length)

    def append(self, features: dict):
        """添加一帧的特征"""
        self._buffer.append(features)

    def get_all(self) -> List[dict]:
        """返回缓冲区中所有帧特征"""
        return list(self._buffer)

    def clear(self):
        """清空缓冲区"""
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)
