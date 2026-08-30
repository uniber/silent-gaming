# Silent Gaming Voice Assistant

A hands-free in-game voice assistant that lets you "talk" without making a sound. It reads your lip movements through the camera, recognizes the command you are mouthing, synthesizes Chinese speech, and routes it into your game's voice channel through a virtual microphone — ideal for quiet environments.

## How it works

```
camera → MediaPipe Face Mesh (468 landmarks)
       → mouth features (MAR + ~42-dim lip-shape vector)
       → movement detection state machine (hysteresis thresholds + validity checks)
       → DTW template matching (fastdtw)
       → cooldown / anti-mistrigger checks (global 800 ms + per-command 2000 ms + 300 ms grace)
       → edge-tts speech synthesis (cached to local WAV)
       → sounddevice → VB-Audio Virtual Cable → game voice channel
```

## Features

- **Lip-reading input**: MediaPipe Face Mesh tracks the mouth; MAR and a scale-invariant lip-shape vector describe each frame.
- **Template matching**: mouth-movement sequences are matched against calibrated templates with DTW (`fastdtw`).
- **Speech synthesis**: `edge-tts` (Microsoft's natural Chinese voice) is the primary engine, with MeloTTS and pre-recorded audio as fallbacks. All audio is cached to local WAV files after first generation.
- **Virtual microphone output**: audio is streamed to a VB-Audio Virtual Cable via `sounddevice`, so the game hears it as microphone input.
- **Multi-layer anti-mistrigger**: mouth-open hysteresis, minimum frame count, DTW confidence threshold, and per-command / global cooldowns.

## Commands

9 commands are predefined in `config.py` (the `COMMANDS` dict). Adding a new one is easy — see [Adding commands](#adding-commands).

| Key | Text | Meaning |
| --- | --- | --- |
| `xian_jiuren` | 先救人 | Rescue first |
| `bangwo_jiaqiang` | 帮我架枪 | Cover me / set up fire |
| `xian_dayao` | 先打药 | Heal first |
| `zuobian` | 左边 | Left |
| `youbian` | 右边 | Right |
| `pigu_lairenle` | 屁股来人了 | Enemy from behind |
| `qianmian_yourren` | 前面有人 | Enemy ahead |
| `jingbu` | 静步 | Walk silently / sneak |
| `zhunbei_shangle` | 准备上了 | About to push |

### Adding commands

1. Add an entry to `COMMANDS` in `config.py`, e.g.:
   ```python
   "fensan": {"text": "分散", "display": "分散"},
   ```
2. Run calibration for the new command:
   ```bash
   python main.py --mode calibrate
   ```
3. (Optional) pre-generate its voice — `recognize` mode does this automatically on first run, or drop a `fensan.wav` into `data/fallback_audio/`.

There is no hard limit on the number of commands — each one just needs its own calibration template.

## Getting started

### 1. Requirements

- Python 3.9+ (MeloTTS fallback requires 3.9+)
- Windows 10/11
- A camera

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes `opencv-python`, `mediapipe`, `numpy`, `fastdtw`, `scipy`, `Pillow`, `edge-tts`, and `ffmpeg`.

- `edge-tts` is the recommended TTS engine (online, Microsoft Chinese voice).
- `ffmpeg` is used to decode the MP3 stream returned by `edge-tts`.
- `sounddevice` is used for audio output — install it with `pip install sounddevice` if not already present.
- MeloTTS is an optional offline fallback: `pip install melo-tts`.

If no TTS engine is available, the program falls back to pre-recorded WAV files in `data/fallback_audio/`.

### 3. Install the virtual audio cable

1. Download [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free).
2. Install and restart.
3. Two new devices appear in Windows:
   - **CABLE Input** (playback end — the program sends audio here)
   - **CABLE Output** (recording end — the game reads this as the microphone)
4. In the game's audio settings, set the microphone to **CABLE Output**.

### 4. Run

#### Test mode (check camera and face detection)

```bash
python main.py --mode test
```

Shows the camera feed, face mesh, live MAR value, and a waveform. Press **Q** to quit.

#### Calibrate mode (record lip templates)

```bash
python main.py --mode calibrate
```

Record each command's lip template (3 repetitions by default). **Space** starts recording (after a 3-second countdown), **R** re-records, **N** skips, **ESC** exits.

> 💡 Face the camera directly, keep the lighting steady, and exaggerate the mouth movement for best results.

#### Recognize mode (normal use)

```bash
python main.py --mode recognize
```

Recognizes lip movements in real time, synthesizes speech, and streams it to the virtual microphone. An in-game overlay shows the current state. Press **Q** to quit.

## Project structure

```
├── main.py                 # Entry point (test / calibrate / recognize modes)
├── config.py               # Commands, thresholds, and paths
├── capture/camera.py       # Threaded camera capture
├── face/
│   ├── landmarker.py       # MediaPipe Face Mesh wrapper
│   └── mouth_features.py   # MAR and lip-shape vector extraction
├── detection/
│   ├── movement_detector.py # Mouth-movement detection state machine
│   └── sequence_buffer.py  # Frame-sequence buffer
├── recognition/
│   ├── template_store.py   # Calibration template storage
│   ├── dtw_matcher.py      # DTW template matching
│   └── recognizer.py       # Recognition orchestrator
├── tts/
│   ├── melo_engine.py      # Speech synthesis (edge-tts first, MeloTTS fallback, with caching)
│   ├── audio_output.py     # sounddevice virtual-cable output
│   └── fallback_player.py  # Pre-recorded audio fallback
├── calibration/
│   ├── calibrator.py       # Calibration logic
│   └── calibration_ui.py   # tkinter calibration UI
├── ui/overlay.py           # In-game status overlay
└── data/
    ├── templates/          # Calibration templates
    ├── audio_cache/        # TTS cache
    └── fallback_audio/     # Pre-recorded audio
```

## Tech stack

| Component | Technology |
| --- | --- |
| Face landmarks | MediaPipe Face Mesh (468 landmarks) |
| Mouth features | MAR + ~42-dim lip-shape vector |
| Movement detection | Hysteresis state machine (MAR threshold + validity checks) |
| Template matching | fastdtw |
| Speech synthesis | edge-tts (primary) / MeloTTS (fallback) |
| Audio output | sounddevice + VB-Audio Virtual Cable |
| UI | tkinter + OpenCV |

## FAQ

**Q: The camera won't open**
A: Try another camera index: `python main.py --mode test --camera 1`.

**Q: Recognition accuracy is low**
A: Recalibrate with clearer, exaggerated mouth movements; keep the lighting steady and face the camera directly. You can also lower `DTW_CONFIDENCE_THRESHOLD` in `config.py` (at the cost of more false triggers).

**Q: The game can't hear the voice**
A: Confirm VB-Audio Virtual Cable is installed, the game's microphone is set to **CABLE Output**, and **CABLE Input** isn't muted in the Windows Volume Mixer.

**Q: No TTS engine is available**
A: Install `edge-tts` (recommended), or put pre-recorded WAV files in `data/fallback_audio/` named after the command key (e.g. `xian_jiuren.wav`).

## License

MIT
