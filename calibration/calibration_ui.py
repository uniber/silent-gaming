"""
校准界面 - tkinter 实现

显示摄像头画面、当前命令、录制状态、进度等
用户通过空格键控制流程推进，不会自动跳过步骤
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import traceback

from config import (
    COMMANDS, MAR_OPEN_THRESHOLD, MAR_CLOSE_THRESHOLD,
    CAMERA_WIDTH, CAMERA_HEIGHT,
)
from face.landmarker import FaceLandmarker
from face.mouth_features import compute_mar, extract_frame_features
from capture.camera import ThreadedCamera
from calibration.calibrator import Calibrator


class CalibrationUI:
    """tkinter 校准界面"""

    def __init__(self, calibrator: Calibrator, camera: ThreadedCamera):
        self._calibrator = calibrator
        self._camera = camera
        self._running = False

        # tkinter 主窗口
        self._root = tk.Tk()
        self._root.title("静默游戏语音助手 - 校准")
        self._root.resizable(False, False)

        # 绑定键盘事件
        self._root.bind('<space>', self._on_space)
        self._root.bind('<r>', self._on_retry)
        self._root.bind('<n>', self._on_skip)
        self._root.bind('<Escape>', self._on_quit)
        self._root.protocol("WM_DELETE_WINDOW", self._on_quit)

        self._build_ui()

    def _build_ui(self):
        """构建界面布局"""
        # 摄像头画面
        self._canvas = tk.Canvas(
            self._root,
            width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
            bg='black'
        )
        self._canvas.pack(padx=10, pady=10)

        # 命令信息
        info_frame = tk.Frame(self._root)
        info_frame.pack(fill='x', padx=10)

        self._cmd_label = tk.Label(
            info_frame, text="按空格键开始校准",
            font=("Microsoft YaHei", 24, "bold"),
            fg="white", bg="#2c3e50"
        )
        self._cmd_label.pack(fill='x', pady=5)

        self._rep_label = tk.Label(
            info_frame, text="",
            font=("Microsoft YaHei", 14),
            fg="#ecf0f1", bg="#2c3e50"
        )
        self._rep_label.pack(fill='x')

        self._status_label = tk.Label(
            info_frame, text="",
            font=("Microsoft YaHei", 12),
            fg="#f39c12", bg="#2c3e50"
        )
        self._status_label.pack(fill='x', pady=5)

        # 进度条
        progress_frame = tk.Frame(self._root)
        progress_frame.pack(fill='x', padx=10, pady=5)

        self._progress = ttk.Progressbar(
            progress_frame, length=400, mode='determinate'
        )
        self._progress.pack(fill='x')

        self._progress_label = tk.Label(
            progress_frame, text="0%",
            font=("Microsoft YaHei", 10)
        )
        self._progress_label.pack()

        # 操作提示
        help_frame = tk.Frame(self._root)
        help_frame.pack(fill='x', padx=10, pady=5)

        help_text = "Space: 开始/下一步 | R: 重录 | N: 跳过 | ESC: 退出"
        tk.Label(
            help_frame, text=help_text,
            font=("Microsoft YaHei", 10),
            fg="#95a5a6"
        ).pack()

    def run(self):
        """启动校准界面"""
        self._running = True

        # 开始校准流程
        self._calibrator.start_calibration()
        self._update_ui()

        # 启动主循环
        self._root.mainloop()

    def _update_ui(self):
        """更新界面（30fps 循环）"""
        if not self._running:
            return

        try:
            self._update_ui_inner()
        except Exception as e:
            print(f"UI更新异常: {e}")
            traceback.print_exc()
            # 出错后继续循环，不要让 UI 停掉
            self._status_label.config(text=f"错误: {e}", fg="#e74c3c")

        # 30fps 循环
        self._root.after(33, self._update_ui)

    def _update_ui_inner(self):
        """UI 更新的核心逻辑"""
        # 获取摄像头帧
        frame = self._camera.get_latest_frame()
        if frame is None:
            return

        # 处理帧（校准逻辑）
        event = self._calibrator.process_frame(frame)

        # 在帧上绘制信息
        display_frame = self._draw_overlay(frame)

        # 转换为 tkinter 可显示的格式
        img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
        img = img.resize((CAMERA_WIDTH, CAMERA_HEIGHT))
        self._photo = ImageTk.PhotoImage(img)
        self._canvas.create_image(0, 0, anchor='nw', image=self._photo)

        # 获取当前状态
        state = self._calibrator.state
        cmd_text = self._calibrator.current_command_text
        cmd_display = self._calibrator.current_command_display
        rep = self._calibrator.current_repetition
        total_rep = self._calibrator.total_repetitions

        # ─── 处理事件（只更新提示文字，不自动推进状态）───
        if event == "RECORDED":
            self._status_label.config(
                text=f"录制成功! ({rep}/{total_rep}) 按空格继续下一次录制",
                fg="#2ecc71"
            )
            # 不调用 next_repetition()！等用户按空格
        elif event == "COMMAND_COMPLETE":
            self._status_label.config(
                text=f"'{cmd_text}' 全部录制完成! 按空格进入下一个命令",
                fg="#2ecc71"
            )
            # 不调用 next_command()！等用户按空格
        elif event == "NO_FACE":
            self._status_label.config(
                text="未检测到人脸，请调整位置",
                fg="#e74c3c"
            )

        # ─── 根据状态更新界面显示 ───
        if state == Calibrator.STATE_COMPLETE:
            self._cmd_label.config(text="校准完成!", fg="#2ecc71")
            self._status_label.config(text="可以关闭窗口，运行识别模式了", fg="#2ecc71")
            self._progress['value'] = 100
            self._progress_label.config(text="100%")
            self._running = False
            self._root.after(5000, self._root.destroy)
            return

        elif state == Calibrator.STATE_COUNTDOWN:
            countdown = self._calibrator.countdown_remaining
            self._cmd_label.config(text=f"请准备: {cmd_text} ({cmd_display})")
            self._rep_label.config(text=f"第 {rep + 1}/{total_rep} 次录制")
            self._status_label.config(
                text=f"倒计时 {countdown:.1f}s - 请对准摄像头",
                fg="#f39c12"
            )

        elif state == Calibrator.STATE_RECORDING:
            detector_state = self._calibrator.detector_state
            self._cmd_label.config(text=f"请做口型: {cmd_text} ({cmd_display})")
            self._rep_label.config(text=f"第 {rep + 1}/{total_rep} 次录制")
            if detector_state == "RECORDING":
                self._status_label.config(
                    text="检测到口型动作，请继续...",
                    fg="#3498db"
                )
            else:
                self._status_label.config(
                    text="请做口型动作...",
                    fg="#f39c12"
                )

        elif state == Calibrator.STATE_RECORDED:
            self._cmd_label.config(text=f"录制成功: {cmd_text} ({cmd_display})")
            self._rep_label.config(text=f"已完成 {rep}/{total_rep} 次")
            # 提示文字已在上面的事件处理中设置
            # 如果没有 event（例如界面刷新），补充提示
            if event is None:
                self._status_label.config(
                    text=f"({rep}/{total_rep}) 按空格继续下一次录制",
                    fg="#2ecc71"
                )

        elif state == Calibrator.STATE_COMMAND_DONE:
            self._cmd_label.config(text=f"'{cmd_text}' 完成!")
            self._rep_label.config(text=f"已完成 {rep}/{total_rep} 次录制")
            if event is None:
                self._status_label.config(
                    text="按空格进入下一个命令",
                    fg="#2ecc71"
                )

        else:  # IDLE
            self._cmd_label.config(text=f"请录制: {cmd_text} ({cmd_display})")
            self._rep_label.config(text=f"第 {rep + 1}/{total_rep} 次录制")
            if event is None:
                self._status_label.config(
                    text="按空格开始录制",
                    fg="#f39c12"
                )

        # 更新进度
        progress = self._calibrator.progress * 100
        self._progress['value'] = progress
        self._progress_label.config(text=f"{progress:.0f}%")

    def _draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """在摄像头帧上绘制覆盖信息"""
        display = frame.copy()
        h, w = display.shape[:2]
        state = self._calibrator.state

        # 录制状态边框
        if state == Calibrator.STATE_COUNTDOWN:
            # 黄色边框 = 倒计时
            cv2.rectangle(display, (0, 0), (w-1, h-1), (0, 255, 255), 4)
            countdown = self._calibrator.countdown_remaining
            cv2.putText(display, f"{countdown:.0f}",
                        (w//2 - 30, h//2), cv2.FONT_HERSHEY_SIMPLEX, 3,
                        (0, 255, 255), 5)
        elif state == Calibrator.STATE_RECORDING:
            # 红色边框 = 录制中
            cv2.rectangle(display, (0, 0), (w-1, h-1), (0, 0, 255), 4)
            cv2.putText(display, "REC",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 2)
        elif state in (Calibrator.STATE_RECORDED, Calibrator.STATE_COMMAND_DONE):
            # 绿色边框 = 录制成功
            cv2.rectangle(display, (0, 0), (w-1, h-1), (0, 255, 0), 4)

        # 显示命令文字
        cmd_text = self._calibrator.current_command_text
        if cmd_text:
            cv2.putText(display, cmd_text,
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

        return display

    def _on_space(self, event=None):
        """空格键：推进到下一步"""
        self._calibrator.advance()

    def _on_retry(self, event=None):
        """R 键：重录"""
        self._calibrator.retry_recording()
        self._status_label.config(text="已重置，按空格重新录制", fg="#f39c12")

    def _on_skip(self, event=None):
        """N 键：跳过当前命令"""
        self._calibrator.skip_command()
        self._status_label.config(text="已跳过，按空格继续", fg="#95a5a6")

    def _on_quit(self, event=None):
        """退出校准"""
        self._running = False
        try:
            self._root.destroy()
        except Exception:
            pass
