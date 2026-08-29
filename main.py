"""
静默游戏语音助手 - 入口

用法:
    python main.py --mode test        # 测试模式：显示摄像头 + 面部网格 + MAR
    python main.py --mode calibrate   # 校准模式：录制口型命令模板
    python main.py --mode recognize   # 识别模式：实时口型识别 + 语音输出
"""

import argparse
import sys
import cv2
import mediapipe as mp
import numpy as np

from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT,
    MAR_OPEN_THRESHOLD, MAR_CLOSE_THRESHOLD,
    LANDMARK_UPPER_INNER_LIP, LANDMARK_LOWER_INNER_LIP,
    LANDMARK_LEFT_CORNER, LANDMARK_RIGHT_CORNER,
    COMMANDS,
)
from capture.camera import ThreadedCamera
from face.landmarker import FaceLandmarker
from face.mouth_features import compute_mar, extract_frame_features
from detection.movement_detector import MovementDetector


def run_test_mode(camera_index=CAMERA_INDEX):
    """测试模式：显示摄像头画面 + 面部网格 + MAR 实时数值"""
    print("=" * 50)
    print("测试模式 - 摄像头 + 面部网格 + MAR")
    print("按 Q 退出")
    print("=" * 50)

    try:
        camera = ThreadedCamera(camera_index)
    except RuntimeError as e:
        print(f"错误: {e}")
        print("请检查摄像头是否已连接，或尝试 --camera 1")
        return

    landmarker = FaceLandmarker()
    detector = MovementDetector()

    # 用于绘制面部网格
    mp_drawing = mp.solutions.drawing_utils
    mp_face_mesh = mp.solutions.face_mesh

    # 嘴部关键点的连接关系
    lip_contour = mp_face_mesh.FACEMESH_LIPS

    # MAR 历史记录（用于绘制波形）
    mar_history = []
    MAX_HISTORY = 120  # 4秒 @30fps

    try:
        while True:
            frame = camera.get_latest_frame()
            if frame is None:
                continue

            landmarks = landmarker.process(frame)

            if landmarks is not None:
                # 计算 MAR
                mar = compute_mar(landmarks)

                # 提取完整特征
                features = extract_frame_features(landmarks)

                # 送入动作检测器
                movement = detector.process_frame_features(features)

                # 记录 MAR 历史
                mar_history.append(mar)
                if len(mar_history) > MAX_HISTORY:
                    mar_history.pop(0)

                # 绘制面部网格
                h, w = frame.shape[:2]
                for idx in [LANDMARK_UPPER_INNER_LIP, LANDMARK_LOWER_INNER_LIP,
                            LANDMARK_LEFT_CORNER, LANDMARK_RIGHT_CORNER]:
                    lm = landmarks[idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

                # 绘制嘴唇轮廓
                for connection in lip_contour:
                    start_idx, end_idx = connection
                    p1 = landmarks[start_idx]
                    p2 = landmarks[end_idx]
                    cv2.line(frame,
                             (int(p1.x * w), int(p1.y * h)),
                             (int(p2.x * w), int(p2.y * h)),
                             (0, 255, 128), 1)

                # MAR 颜色：闭合=绿，中间=黄，张开=红
                if mar < MAR_CLOSE_THRESHOLD:
                    color = (0, 255, 0)    # 绿
                    state = "闭合"
                elif mar < MAR_OPEN_THRESHOLD:
                    color = (0, 255, 255)  # 黄
                    state = "半开"
                else:
                    color = (0, 0, 255)    # 红
                    state = "张开"

                # 在画面上显示 MAR 数值和状态
                cv2.putText(frame, f"MAR: {mar:.3f} ({state})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            color, 2)
                # MAR 阈值线
                cv2.putText(frame, f"Open threshold: {MAR_OPEN_THRESHOLD}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255), 1)
                cv2.putText(frame, f"Close threshold: {MAR_CLOSE_THRESHOLD}",
                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 1)

                # 检测器状态
                det_state = detector.get_state()
                cv2.putText(frame, f"Detector: {det_state}",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 200, 0), 2)

                if movement is not None:
                    cv2.putText(frame, f"MOVEMENT DETECTED! ({len(movement)} frames)",
                                (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 255), 2)

                # MAR 柱状图
                bar_x, bar_y = 10, 170
                bar_w, bar_h = 200, 20
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + bar_w, bar_y + bar_h),
                              (50, 50, 50), -1)
                mar_fill = min(mar / 1.0, 1.0)  # 归一化到 0-1
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + int(bar_w * mar_fill), bar_y + bar_h),
                              color, -1)
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + bar_w, bar_y + bar_h),
                              (200, 200, 200), 1)

                # MAR 历史波形图
                if len(mar_history) > 1:
                    graph_x, graph_y = 230, 30
                    graph_w, graph_h = 380, 100
                    cv2.rectangle(frame, (graph_x, graph_y),
                                  (graph_x + graph_w, graph_y + graph_h),
                                  (30, 30, 30), -1)
                    cv2.rectangle(frame, (graph_x, graph_y),
                                  (graph_x + graph_w, graph_y + graph_h),
                                  (100, 100, 100), 1)

                    # 绘制阈值线
                    open_y = int(graph_y + graph_h * (1 - MAR_OPEN_THRESHOLD))
                    close_y = int(graph_y + graph_h * (1 - MAR_CLOSE_THRESHOLD))
                    cv2.line(frame, (graph_x, open_y),
                             (graph_x + graph_w, open_y), (0, 0, 200), 1)
                    cv2.line(frame, (graph_x, close_y),
                             (graph_x + graph_w, close_y), (0, 200, 0), 1)

                    # 绘制波形
                    for i in range(1, len(mar_history)):
                        x1 = graph_x + int((i - 1) * graph_w / MAX_HISTORY)
                        x2 = graph_x + int(i * graph_w / MAX_HISTORY)
                        y1 = int(graph_y + graph_h * (1 - min(mar_history[i-1], 1.0)))
                        y2 = int(graph_y + graph_h * (1 - min(mar_history[i], 1.0)))
                        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 128), 1)

                    cv2.putText(frame, "MAR History", (graph_x, graph_y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

            else:
                cv2.putText(frame, "No face detected",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255), 2)

            cv2.imshow("Silent Gaming - Test Mode", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        landmarker.release()
        cv2.destroyAllWindows()


def run_calibrate_mode(camera_index=CAMERA_INDEX):
    """校准模式"""
    try:
        from calibration.calibration_ui import CalibrationUI
        from recognition.template_store import TemplateStore
        from calibration.calibrator import Calibrator
    except ImportError as e:
        print(f"校准模块导入失败: {e}")
        print("请确保所有模块已正确安装")
        return

    try:
        camera = ThreadedCamera(camera_index)
    except RuntimeError as e:
        print(f"错误: {e}")
        print("请检查摄像头是否已连接，或尝试 --camera 1")
        return

    landmarker = FaceLandmarker()
    template_store = TemplateStore()
    calibrator = Calibrator(template_store, landmarker)

    ui = CalibrationUI(calibrator, camera)
    try:
        ui.run()
    finally:
        camera.release()
        landmarker.release()


def run_recognize_mode(camera_index=CAMERA_INDEX):
    """识别模式"""
    try:
        from recognition.recognizer import Recognizer
        from recognition.template_store import TemplateStore
        from recognition.dtw_matcher import DTWMatcher
        from tts.melo_engine import MeloEngine
        from tts.audio_output import AudioOutput
        from ui.overlay import GameOverlay
    except ImportError as e:
        print(f"识别模块导入失败: {e}")
        print("请确保所有模块已正确安装")
        return

    try:
        camera = ThreadedCamera(camera_index)
    except RuntimeError as e:
        print(f"错误: {e}")
        print("请检查摄像头是否已连接，或尝试 --camera 1")
        return

    landmarker = FaceLandmarker()

    template_store = TemplateStore()
    templates = template_store.load_all_templates()
    if not templates:
        print("未找到校准模板！请先运行: python main.py --mode calibrate")
        camera.release()
        landmarker.release()
        return

    dtw_matcher = DTWMatcher()
    melo_engine = MeloEngine()
    audio_output = AudioOutput()

    # 提示音频状态
    if audio_output.using_virtual_cable:
        print(f"[OK] 虚拟线缆: {audio_output.device_name}")
    else:
        print(f"[!] 未检测到虚拟线缆，使用默认输出: {audio_output.device_name}")
        print("    提示: 安装 VB-Audio Virtual Cable 可将语音输出到游戏")

    if melo_engine.available:
        print(f"[OK] 语音合成 ({melo_engine.engine_type})")
        print("    正在预生成语音缓存...")
        melo_engine.preload_all()
    else:
        print(f"[!] 语音合成不可用: {melo_engine.init_error}")
        print("    将使用预录音频 (data/fallback_audio/)")

    overlay = GameOverlay()

    recognizer = Recognizer(
        template_store=template_store,
        dtw_matcher=dtw_matcher,
        tts_engine=melo_engine,
        audio_output=audio_output,
    )

    print("=" * 50)
    print(f"识别模式 - 已加载 {len(templates)} 个命令模板")
    print("按 Q 退出")
    print("=" * 50)

    # 识别历史（用于在屏幕上显示最近的识别结果）
    recognize_history = []  # [(command_key, confidence, timestamp), ...]
    MAX_HISTORY = 5

    try:
        while True:
            frame = camera.get_latest_frame()
            if frame is None:
                continue

            result = recognizer.process_frame(frame)
            status = recognizer.get_status()
            overlay.update_status(
                state=status["state"],
                command=status.get("last_command"),
                confidence=status.get("last_confidence", 0.0),
            )

            # 记录识别结果
            if result is not None:
                import time
                recognize_history.append((result, status.get("last_confidence", 0), time.time()))
                if len(recognize_history) > MAX_HISTORY:
                    recognize_history.pop(0)

            # ─── 在摄像头画面上叠加识别状态 ───
            display_frame = frame.copy()
            h, w = display_frame.shape[:2]

            # 半透明底栏（底部区域显示识别结果）
            bar_height = 40 + len(recognize_history) * 35
            bar_y = h - bar_height
            overlay_bg = display_frame[bar_y:h].copy()
            overlay_bg[:] = (overlay_bg * 0.4).astype(np.uint8)  # 变暗
            cv2.addWeighted(overlay_bg, 0.6, display_frame[bar_y:h], 0.4, 0, display_frame[bar_y:h])

            # 状态指示
            state_text = status.get("state", "IDLE")
            state_colors = {
                "IDLE": (0, 200, 0),
                "DETECTING": (0, 200, 255),
                "MATCHING": (0, 165, 255),
                "SPEAKING": (255, 100, 100),
                "COOLDOWN": (150, 150, 150),
                "NO_FACE": (0, 0, 255),
                "GRACE": (150, 150, 150),
            }
            state_color = state_colors.get(state_text, (200, 200, 200))

            # 左上角: 状态
            cv2.putText(display_frame, f"[{state_text}]",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        state_color, 2)

            # MAR 值
            mar = status.get("current_mar", 0)
            if mar > MAR_OPEN_THRESHOLD:
                mar_color = (0, 0, 255)
            elif mar > MAR_CLOSE_THRESHOLD:
                mar_color = (0, 255, 255)
            else:
                mar_color = (0, 200, 0)
            cv2.putText(display_frame, f"MAR:{mar:.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        mar_color, 1)

            # 底栏: 识别历史
            cv2.putText(display_frame, "Recognized:",
                        (10, bar_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)

            import time
            now = time.time()
            for i, (cmd_key, conf, t) in enumerate(recognize_history):
                cmd = COMMANDS.get(cmd_key, {})
                cmd_text = cmd.get("text", "?")
                cmd_display = cmd.get("display", "")
                age = now - t

                # 新识别的命令更亮，旧的渐暗
                alpha = max(0.3, 1.0 - age / 10.0)
                color = (int(0 * alpha), int(255 * alpha), int(255 * alpha))

                y_pos = bar_y + 55 + i * 35
                cv2.putText(display_frame, f"{cmd_text} ({cmd_display}) {conf:.0%}",
                            (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            color, 2)

                # 新识别的加标记
                if age < 2.0:
                    cv2.putText(display_frame, "NEW",
                                (280, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 255), 1)

            # 如果正在播报，画面边框闪烁
            if state_text == "SPEAKING":
                cv2.rectangle(display_frame, (0, 0), (w-1, h-1), (0, 200, 255), 4)
                cmd_key = status.get("last_command", "")
                if cmd_key:
                    cmd = COMMANDS.get(cmd_key, {})
                    # 大字显示正在播报的命令
                    cv2.putText(display_frame, cmd.get("text", ""),
                                (w//2 - 40, h//2), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                                (0, 255, 255), 3)

            cv2.imshow("Silent Gaming - Recognize", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        landmarker.release()
        audio_output.close()
        overlay.hide()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="静默游戏语音助手 - 用口型代替语音开麦"
    )
    parser.add_argument(
        "--mode", choices=["calibrate", "recognize", "test"],
        default="test",
        help="运行模式: test=测试, calibrate=校准, recognize=识别"
    )
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help="摄像头索引 (默认: 0)"
    )
    args = parser.parse_args()

    if args.mode == "test":
        run_test_mode(args.camera)
    elif args.mode == "calibrate":
        run_calibrate_mode(args.camera)
    elif args.mode == "recognize":
        run_recognize_mode(args.camera)


if __name__ == "__main__":
    main()
