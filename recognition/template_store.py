"""
校准模板存储 - 保存和加载口型命令模板

每个命令存储多次录制（.npy 文件），用 JSON 记录元数据
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from config import TEMPLATES_DIR, CALIBRATION_REPETITIONS


class TemplateStore:
    """管理校准模板的存取"""

    def __init__(self, templates_dir=TEMPLATES_DIR):
        self._dir = templates_dir
        os.makedirs(self._dir, exist_ok=True)

    def save_template(self, command_key: str, sequences: List[np.ndarray]):
        """
        保存一个命令的所有录制序列

        Args:
            command_key: 命令键名（如 "chong"）
            sequences: 录制的唇形向量序列列表，每个 shape=(T, feature_dim)
        """
        manifest_path = os.path.join(self._dir, f"{command_key}.json")

        # 保存每个序列为 .npy 文件
        recordings = []
        for i, seq in enumerate(sequences):
            npy_filename = f"{command_key}_{i}.npy"
            npy_path = os.path.join(self._dir, npy_filename)
            np.save(npy_path, seq)
            recordings.append({
                "index": i,
                "features_file": npy_filename,
                "num_frames": len(seq),
            })

        # 保存元数据 JSON
        manifest = {
            "command_key": command_key,
            "recordings": recordings,
        }
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    def append_recording(self, command_key: str, sequence: np.ndarray) -> int:
        """
        为已有命令追加一次录制

        Returns:
            追加后的总录制次数
        """
        manifest_path = os.path.join(self._dir, f"{command_key}.json")

        if os.path.exists(manifest_path):
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
        else:
            manifest = {"command_key": command_key, "recordings": []}

        i = len(manifest["recordings"])
        npy_filename = f"{command_key}_{i}.npy"
        npy_path = os.path.join(self._dir, npy_filename)
        np.save(npy_path, sequence)

        manifest["recordings"].append({
            "index": i,
            "features_file": npy_filename,
            "num_frames": len(sequence),
        })

        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        return len(manifest["recordings"])

    def load_templates(self, command_key: str) -> List[np.ndarray]:
        """
        加载一个命令的所有录制模板

        Returns:
            唇形向量序列列表
        """
        manifest_path = os.path.join(self._dir, f"{command_key}.json")
        if not os.path.exists(manifest_path):
            return []

        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)

        sequences = []
        for rec in manifest.get("recordings", []):
            npy_path = os.path.join(self._dir, rec["features_file"])
            if os.path.exists(npy_path):
                try:
                    seq = np.load(npy_path)
                    sequences.append(seq)
                except Exception:
                    continue  # 跳过损坏的文件

        return sequences

    def load_all_templates(self) -> Dict[str, List[np.ndarray]]:
        """加载所有已校准命令的模板"""
        templates = {}
        if not os.path.exists(self._dir):
            return templates

        for filename in os.listdir(self._dir):
            if filename.endswith(".json"):
                command_key = filename[:-5]  # 去掉 .json
                seqs = self.load_templates(command_key)
                if seqs:
                    templates[command_key] = seqs

        return templates

    def has_template(self, command_key: str) -> bool:
        manifest_path = os.path.join(self._dir, f"{command_key}.json")
        return os.path.exists(manifest_path)

    def delete_template(self, command_key: str):
        """删除一个命令的所有模板文件"""
        manifest_path = os.path.join(self._dir, f"{command_key}.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
            for rec in manifest.get("recordings", []):
                npy_path = os.path.join(self._dir, rec["features_file"])
                if os.path.exists(npy_path):
                    os.remove(npy_path)
            os.remove(manifest_path)

    def list_calibrated_commands(self) -> List[str]:
        """列出所有已校准的命令"""
        commands = []
        if not os.path.exists(self._dir):
            return commands
        for filename in os.listdir(self._dir):
            if filename.endswith(".json"):
                commands.append(filename[:-5])
        return commands

    def get_recording_count(self, command_key: str) -> int:
        """获取一个命令的录制次数"""
        manifest_path = os.path.join(self._dir, f"{command_key}.json")
        if not os.path.exists(manifest_path):
            return 0
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
            return len(manifest.get("recordings", []))
        except Exception:
            return 0
