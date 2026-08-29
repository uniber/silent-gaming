"""
DTW 模板匹配 - 使用 fastdtw 比较口型序列与校准模板
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import DTW_CONFIDENCE_THRESHOLD

try:
    from fastdtw import fastdtw
    HAS_FASTDTW = True
except ImportError:
    HAS_FASTDTW = False


class DTWMatcher:
    """使用 DTW 算法匹配口型动作序列与预存模板"""

    def __init__(self, confidence_threshold=DTW_CONFIDENCE_THRESHOLD,
                 radius=5):
        if not HAS_FASTDTW:
            raise ImportError(
                "fastdtw 未安装，请运行: pip install fastdtw"
            )
        self._threshold = confidence_threshold
        self._radius = radius

    def compute_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """
        计算两个序列之间的原始 DTW 距离

        Args:
            seq1: shape=(T1, feature_dim)
            seq2: shape=(T2, feature_dim)

        Returns:
            DTW 距离值
        """
        distance, path = fastdtw(seq1, seq2, radius=self._radius,
                                 dist=self._euclidean)
        return float(distance)

    def compute_normalized_distance(self, seq1: np.ndarray,
                                     seq2: np.ndarray) -> float:
        """
        计算归一化 DTW 距离（除以路径长度，使不同长度序列可比）

        Returns:
            每步平均 DTW 距离
        """
        distance, path = fastdtw(seq1, seq2, radius=self._radius,
                                 dist=self._euclidean)
        path_length = len(path)
        if path_length == 0:
            return float('inf')
        return float(distance) / path_length

    def match(self, sequence: np.ndarray,
              templates: Dict[str, List[np.ndarray]]
              ) -> Tuple[Optional[str], float]:
        """
        将一个口型序列与所有模板匹配，返回最佳匹配

        Args:
            sequence: 待匹配的口型序列, shape=(T, feature_dim)
            templates: {command_key: [seq1, seq2, ...]}

        Returns:
            (best_command_key, confidence)
            如果最佳置信度低于阈值，command_key 为 None
        """
        if not templates or len(sequence) == 0:
            return None, 0.0

        best_key = None
        best_distance = float('inf')

        for command_key, recordings in templates.items():
            for template in recordings:
                try:
                    dist = self.compute_normalized_distance(sequence, template)
                    if dist < best_distance:
                        best_distance = dist
                        best_key = command_key
                except Exception:
                    continue  # 跳过匹配失败的模板

        # 将距离转换为置信度：confidence = 1.0 - normalized_distance
        # 归一化距离越小，置信度越高
        confidence = max(0.0, 1.0 - best_distance)

        if confidence < self._threshold:
            return None, confidence

        return best_key, confidence

    @staticmethod
    def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
        """欧几里得距离（fastdtw 的 dist 函数）"""
        return float(np.sqrt(np.sum((a - b) ** 2)))
