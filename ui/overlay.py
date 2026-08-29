"""
游戏内状态浮窗 - 始终置顶的小窗口显示识别状态
"""

from __future__ import annotations

import tkinter as tk
from typing import Optional

from config import COMMANDS


class GameOverlay:
    """小型始终置顶的浮窗，显示当前识别状态"""

    def __init__(self):
        self._root = None
        self._visible = False

        # 状态颜色
        self._state_colors = {
            "IDLE": "#2ecc71",       # 绿
            "DETECTING": "#f39c12",  # 黄
            "MATCHING": "#e67e22",   # 橙
            "SPEAKING": "#3498db",   # 蓝
            "COOLDOWN": "#95a5a6",   # 灰
            "NO_FACE": "#e74c3c",    # 红
            "GRACE": "#95a5a6",      # 灰
        }

        self._state_labels = {
            "IDLE": "待机",
            "DETECTING": "检测中",
            "MATCHING": "匹配中",
            "SPEAKING": "播报中",
            "COOLDOWN": "冷却中",
            "NO_FACE": "未检测到人脸",
            "GRACE": "静默期",
        }

        self._create_window()

    def _create_window(self):
        """创建浮窗"""
        self._root = tk.Tk()
        self._root.title("SilentGaming")
        self._root.geometry("200x60+1720+10")  # 右上角
        self._root.attributes('-topmost', True)
        self._root.overrideredirect(True)  # 无边框

        # 半透明背景
        self._root.configure(bg='#1a1a2e')

        # 状态指示器
        frame = tk.Frame(self._root, bg='#1a1a2e')
        frame.pack(fill='both', expand=True, padx=5, pady=5)

        # 状态点
        self._dot_canvas = tk.Canvas(frame, width=12, height=12,
                                      bg='#1a1a2e', highlightthickness=0)
        self._dot_canvas.pack(side='left', padx=(0, 5))
        self._dot = self._dot_canvas.create_oval(2, 2, 10, 10,
                                                   fill='#2ecc71', outline='')

        # 状态文字
        self._status_label = tk.Label(
            frame, text="待机",
            font=("Microsoft YaHei", 10),
            fg="#ecf0f1", bg='#1a1a2e'
        )
        self._status_label.pack(side='left')

        # 命令文字
        self._cmd_label = tk.Label(
            self._root, text="",
            font=("Microsoft YaHei", 9),
            fg="#bdc3c7", bg='#1a1a2e'
        )
        self._cmd_label.pack(padx=5, pady=(0, 3))

        # 不抢焦点
        self._root.attributes('-topmost', True)
        try:
            self._root.attributes('-alpha', 0.85)  # 略微透明
        except Exception:
            pass

        # 隐藏到系统托盘（最小化时不显示）
        self._root.withdraw()
        self._visible = False

    def show(self):
        """显示浮窗"""
        if self._root:
            self._root.deiconify()
            self._visible = True

    def hide(self):
        """隐藏浮窗"""
        if self._root:
            self._root.withdraw()
            self._visible = False

    def update_status(self, state: str, command: Optional[str] = None,
                      confidence: float = 0.0):
        """更新浮窗状态"""
        if not self._visible or not self._root:
            return

        try:
            # 更新颜色
            color = self._state_colors.get(state, "#95a5a6")
            self._dot_canvas.itemconfig(self._dot, fill=color)

            # 更新状态文字
            label = self._state_labels.get(state, state)
            self._status_label.config(text=label, fg=color)

            # 更新命令文字
            if command and command in COMMANDS:
                cmd_text = COMMANDS[command]["text"]
                self._cmd_label.config(
                    text=f"{cmd_text} ({confidence:.0%})"
                )
            elif state == "SPEAKING":
                pass  # 保持上一个命令显示
            else:
                self._cmd_label.config(text="")

            # 处理 tkinter 事件
            self._root.update_idletasks()
            self._root.update()
        except Exception:
            pass  # 窗口可能已关闭

    def is_visible(self) -> bool:
        return self._visible

    def destroy(self):
        """销毁浮窗"""
        if self._root:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None
