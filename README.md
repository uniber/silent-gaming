# 静默游戏语音助手 (Silent Gaming Voice Assistant)

通过摄像头识别口型，自动生成语音并输出到虚拟麦克风。让你在安静环境中也能"开麦"交流，不发出声音打扰他人。

## 功能

- 🎮 **30 个预设中文游戏命令**：冲、撤、躲、救人、掩护、左边、右边、小心 等
- 👄 **摄像头口型识别**：MediaPipe 提取嘴部关键点，DTW 模板匹配
- 🔊 **中文语音合成**：MeloTTS 本地生成语音（支持声音克隆）
- 🎤 **虚拟麦克风输出**：通过 VB-Audio Virtual Cable 输出到游戏语音通道
- 🎯 **多层防误触**：动作复杂度过滤 + DTW 置信度 + 冷却时间 + 静默期

## 快速开始

### 1. 环境要求

- Python 3.8+（推荐 3.9 或 3.10）
- Windows 10/11
- 摄像头

### 2. 安装依赖

```bash
pip install opencv-python mediapipe==0.10.9 numpy fastdtw scipy Pillow
```

**PyAudio 安装**（Windows 特殊）：

如果 `pip install pyaudio` 失败，下载预编译 wheel：
- [Python 3.8](https://files.pythonhosted.org/packages/06/34/21c4a39e1c476e1647e0154c5e30c0b1e86d5f19a30a9b2b7c7d94e2eb77/PyAudio-0.2.14-cp38-cp38-win_amd64.whl)
- [Python 3.9](https://files.pythonhosted.org/packages/44/10/52c4a3a6070e0d1e4e5621a7b0b06e6afb5b0b0e7d0c8c7f3c7c8b0e6d0c/PyAudio-0.2.14-cp39-cp39-win_amd64.whl)
- [Python 3.10](https://files.pythonhosted.org/packages/4a/01/67b0a3c3e6c4d9b5d0a5e7b1c5c5e5a7c7e1c1d0b5a5a5a5a5a5a5a5a5a5a/PyAudio-0.2.14-cp310-cp310-win_amd64.whl)

```bash
# 下载后安装
pip install PyAudio-0.2.14-cp38-cp38-win_amd64.whl
```

**MeloTTS 安装**（可选，语音合成）：

```bash
pip install melo-tts
```

如果不装 MeloTTS，可以将预录的 WAV 文件放入 `data/fallback_audio/` 目录作为备用。

### 3. 安装虚拟音频线缆

1. 下载 [VB-Audio Virtual Cable](https://vb-audio.com/Cable/)（免费）
2. 安装后重启电脑
3. Windows 会出现两个新设备：
   - **CABLE Input**（输出端 - 程序把音频发到这里）
   - **CABLE Output**（输入端 - 游戏从这里读取麦克风）
4. 在游戏设置中将麦克风设为 **CABLE Output**

### 4. 使用

#### 测试模式（检查摄像头和人脸检测）

```bash
python main.py --mode test
```

- 显示摄像头画面、面部网格、MAR 实时数值和波形图
- 按 **Q** 退出

#### 校准模式（录制口型模板）

```bash
python main.py --mode calibrate
```

- 逐个命令录制口型模板，每个命令录 3 次
- **空格**：开始录制（3秒倒计时后）
- **R**：重录当前次
- **N**：跳过当前命令
- **ESC**：退出

> 💡 校准时尽量保持光线充足，正对摄像头，口型动作清晰夸张

#### 识别模式（正式使用）

```bash
python main.py --mode recognize
```

- 实时识别口型，匹配命令后自动生成语音输出到虚拟麦克风
- 游戏内浮窗显示当前状态
- 按 **Q** 退出

## 预设命令列表

| 命令 | 文字 | 说明 |
|------|------|------|
| 冲 | 冲 | 冲锋 |
| 撤 | 撤 | 撤退 |
| 躲 | 躲 | 躲避 |
| 开 | 开 | 开火 |
| 停 | 停 | 停止 |
| 救人 | 救人 | 救人 |
| 掩护 | 掩护 | 掩护 |
| 换弹 | 换弹 | 换弹 |
| 左边 | 左边 | 左边 |
| 右边 | 右边 | 右边 |
| 小心 | 小心 | 小心 |
| 收到 | 收到 | 收到 |
| 集合 | 集合 | 集合 |
| 奶我 | 奶我 | 需要治疗 |
| 开大 | 开大 | 释放大招 |
| 跟着我 | 跟着我 | 跟随 |
| 守这里 | 守这里 | 防守 |
| 去A点 | 去A点 | 进攻A点 |
| 去B点 | 去B点 | 进攻B点 |
| 需要帮助 | 需要帮助 | 求助 |
| 敌人方向 | 敌人方向 | 报点 |
| 我在这里 | 我在这里 | 位置 |
| 小心后面 | 小心后面 | 警告 |
| 弹药不足 | 弹药不足 | 补给 |
| 需要治疗 | 需要治疗 | 求奶 |
| 退 | 退 | 后退 |
| 上 | 上 | 进攻 |
| 不行 | 不行 | 否定 |
| 好的 | 好的 | 肯定 |
| 顶 | 顶 | 顶住 |

## 项目结构

```
├── main.py                 # 入口（test/calibrate/recognize 三种模式）
├── config.py               # 全局配置（命令、阈值、路径）
├── capture/camera.py       # 线程化摄像头采集
├── face/
│   ├── landmarker.py       # MediaPipe Face Mesh 封装
│   └── mouth_features.py   # 嘴部特征提取（MAR、唇形向量）
├── detection/
│   ├── movement_detector.py # 口型动作检测状态机
│   └── sequence_buffer.py  # 帧序列缓冲区
├── recognition/
│   ├── template_store.py   # 校准模板存取
│   ├── dtw_matcher.py      # DTW 模板匹配
│   └── recognizer.py       # 识别编排器
├── tts/
│   ├── melo_engine.py      # MeloTTS 语音合成（带缓存）
│   ├── audio_output.py     # PyAudio 虚拟线缆输出
│   └── fallback_player.py  # 预录音频备用
├── calibration/
│   ├── calibrator.py       # 校准流程逻辑
│   └── calibration_ui.py   # tkinter 校准界面
├── ui/overlay.py           # 游戏内状态浮窗
└── data/
    ├── templates/          # 校准模板
    ├── audio_cache/        # TTS 缓存
    └── fallback_audio/     # 预录音频
```

## 工作原理

```
摄像头 → MediaPipe Face Mesh → 478个关键点
    → 嘴部特征提取（MAR + 42维唇形向量）
    → 动作检测状态机（滞后阈值 + 有效性验证）
    → DTW 模板匹配（fastdtw）
    → 冷却检查（全局 800ms + 命令 2000ms）
    → MeloTTS 语音合成
    → PyAudio → VB-Audio Virtual Cable → 游戏语音
```

## 常见问题

### Q: PyAudio 安装失败
A: Windows 上需要预编译 wheel，见上方安装说明。或者尝试：
```bash
pip install pipwin
pipwin install pyaudio
```

### Q: 摄像头打不开
A: 尝试不同的摄像头索引：`python main.py --mode test --camera 1`

### Q: 识别准确率低
A:
1. 重新校准，确保口型清晰夸张
2. 保持光线充足
3. 正对摄像头
4. 减少 `config.py` 中的 `DTW_CONFIDENCE_THRESHOLD`（但可能增加误触发）

### Q: 游戏里听不到声音
A:
1. 确认已安装 VB-Audio Virtual Cable
2. 游戏麦克风设置选择 "CABLE Output"
3. 检查 Windows 音量混合器中 CABLE Input 是否静音

### Q: 没有安装 MeloTTS
A: 将预录 WAV 文件放入 `data/fallback_audio/` 目录，文件名与命令键名对应（如 `chong.wav`、`jiuren.wav`）

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 人脸关键点 | MediaPipe Face Mesh | 478 个关键点，实时 30fps |
| 动作检测 | 滞后状态机 | MAR 阈值 + 有效性验证 |
| 模板匹配 | fastdtw | 动态时间规整，短序列快速匹配 |
| 语音合成 | MeloTTS | 本地中文 TTS，CPU 友好 |
| 音频输出 | PyAudio + VB-Cable | 虚拟麦克风 |
| 界面 | tkinter + OpenCV | 校准界面 + 游戏浮窗 |

## License

MIT
