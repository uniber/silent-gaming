"""
静默游戏语音助手 - 全局配置
"""

import os

# ─── 中文游戏命令定义 ───────────────────────────────────────────
COMMANDS = {
    "xian_jiuren":    {"text": "先救人",   "display": "先救人"},
    "bangwo_jiaqiang": {"text": "帮我架枪", "display": "帮我架枪"},
    "xian_dayao":     {"text": "先打药",   "display": "先打药"},
    "zuobian":        {"text": "左边",     "display": "左边"},
    "youbian":        {"text": "右边",     "display": "右边"},
    "pigu_lairenle":  {"text": "屁股来人了", "display": "屁股来人了"},
    "qianmian_yourren": {"text": "前面有人", "display": "前面有人"},
    "jingbu":         {"text": "静步",     "display": "静步"},
    "zhunbei_shangle": {"text": "准备上了", "display": "准备上了"},
}

# ─── MediaPipe 嘴部关键点索引 ───────────────────────────────────
LANDMARK_UPPER_INNER_LIP = 13  # 上唇内中心
LANDMARK_LOWER_INNER_LIP = 14  # 下唇内中心
LANDMARK_LEFT_CORNER = 61      # 左嘴角
LANDMARK_RIGHT_CORNER = 291    # 右嘴角

# 唇轮廓关键点（用于唇形向量）
UPPER_LIP_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
LOWER_LIP_INDICES = [146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

# ─── 动作检测阈值 ──────────────────────────────────────────────
MAR_OPEN_THRESHOLD = 0.35      # MAR 高于此值 = 嘴张开（开始检测）
MAR_CLOSE_THRESHOLD = 0.20     # MAR 低于此值 = 嘴闭合（结束检测）
MOVEMENT_MIN_FRAMES = 5        # 最少帧数（~167ms@30fps），过滤误触
MOVEMENT_MAX_FRAMES = 60       # 最大帧数（~2s@30fps），超过强制结束
MOVEMENT_IDLE_TIMEOUT = 15     # 低 MAR 连续帧数，强制结束序列

# 动作有效性验证
MIN_MAR_PEAKS = 1              # 序列中最少 MAR 峰值数
MIN_LIP_SHAPE_VARIANCE = 0.001 # 唇形向量最低方差（过滤纯张嘴闭嘴）

# ─── 识别参数 ──────────────────────────────────────────────────
DTW_CONFIDENCE_THRESHOLD = 0.65  # DTW 匹配最低置信度
CALIBRATION_REPETITIONS = 3      # 每个命令录制次数

# ─── 冷却时间 ──────────────────────────────────────────────────
COMMAND_COOLDOWN_MS = 2000       # 同一命令冷却（毫秒）
GLOBAL_COOLDOWN_MS = 800         # 全局冷却（毫秒）
POST_TRIGGER_GRACE_MS = 300      # 触发后静默期（毫秒）

# ─── 摄像头参数 ────────────────────────────────────────────────
CAMERA_INDEX = 0
CAMERA_FPS = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# ─── 音频参数 ──────────────────────────────────────────────────
TTS_SAMPLE_RATE = 44100
TTS_SPEED = 1.0
CABLE_KEYWORD = "CABLE Input"
AUDIO_BUFFER_SIZE = 1024

# ─── 路径 ─────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TEMPLATES_DIR = os.path.join(DATA_DIR, "templates")
AUDIO_CACHE_DIR = os.path.join(DATA_DIR, "audio_cache")
FALLBACK_AUDIO_DIR = os.path.join(DATA_DIR, "fallback_audio")

# 确保目录存在
for d in [DATA_DIR, TEMPLATES_DIR, AUDIO_CACHE_DIR, FALLBACK_AUDIO_DIR]:
    os.makedirs(d, exist_ok=True)
