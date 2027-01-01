# XTTS-WebUI v2.0

<div align="center">

**A fast, modern local studio for Coqui XTTS v2 — powered by FastAPI, `xtts-core`, and an embedded Studio SPA (zero Node.js required).**

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20xtts--core-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Zero Node.js](https://img.shields.io/badge/Frontend-Embedded%20SPA%20(No%20Node.js)-22C55E)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

English · [Русский](README.ru.md) · [Português](README_pt-BR.md)

</div>

---

![XTTS-WebUI v2 Studio](docs/assets/studio.png)

## What's New in v2.0.0

- **Gradio replaced with FastAPI + Embedded Studio SPA** — responsive waveform player, instant tab switching, keyboard shortcuts, EN/RU UI, and zero Gradio dependency conflicts.
- **Zero Node.js required** — the pre-built SPA lives in `web/dist/` and is served directly by `python app.py` on `http://127.0.0.1:8010`.
- **Powered by `xtts-core>=0.1.0`** — thread-safe inference, cached speaker latents, streaming WAV output, PyTorch 2.6+ checkpoint compatibility, and VRAM presets (`8gb`, `12gb`, `24gb`).
- **Lean core dependencies** — ~20 legacy/conflicting packages removed from `requirements.txt`. Heavy plugins (**RVC / OpenVoice**, **Resemble Enhance**, **Audio Translate**) are strictly optional via `requirements-plugins.txt` or `pip install .[rvc,translate]`.

![XTTS-WebUI v2 Batch & Subtitles](docs/assets/batch.png)

---

## Key Features

- **Text2Voice Studio & Streaming** — synthesize any text in 17 languages with real-time WAV streaming (`/api/v2/tts/stream`), waveform visualization, presets (`Natural`, `Expressive`, `Stable`), and persistent take history.
- **Voice Library** — upload custom `.wav` / `.mp3` / `.ogg` / `.flac` samples, preview audio directly in the browser, or delete voices safely.
- **Batch & Subtitles (`.txt`, `.srt`, `.ass`)** — multi-file batch synthesis with live SSE progress, optional subtitle timing synchronization, and one-click ZIP export.
- **Models Manager** — switch between official XTTS checkpoints (`v2.0.2`, `v2.0.3`, `main`), import fine-tuned `.zip` checkpoints, or remove unused local models.
- **Optional Plugins (flagged & capability-aware via `/api/v2/health`)**:
  - **Voice2Voice (RVC & OpenVoice)** — enable with `--rvc`
  - **Resemble Enhance** — studio denoising & enhancement (`--resemble`)
  - **Audio Translate** — Whisper transcription + translation + XTTS dubbing (`--translate`)

---

## Quick Start

### 1. Install (Linux / macOS)

```bash
git clone https://github.com/daswer123/xtts-webui.git
cd xtts-webui
chmod +x install.sh start_xtts_webui.sh
./install.sh
./start_xtts_webui.sh
```

> Override PyTorch wheel if needed:
> `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./install.sh` (RTX 50xx) or `.../cpu` (CPU only).
> Install optional plugins too: `INSTALL_PLUGINS=1 ./install.sh`.

### 2. Install (Windows)

```bat
git clone https://github.com/daswer123/xtts-webui.git
cd xtts-webui
install.bat
start_xtts_webui.bat
```

Open **http://127.0.0.1:8010** in your browser.

### 3. Docker

```bash
docker build -t xtts-webui:2.0.0 .
docker run --gpus all -p 8010:8010 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/speakers:/app/speakers \
  -v $(pwd)/output:/app/output \
  xtts-webui:2.0.0
```

---

## CLI Flags

```bash
python app.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `-hs`, `--host` | `127.0.0.1` | Host interface to bind |
| `-p`, `--port` | `8010` | HTTP port |
| `-d`, `--device` | `auto` | `auto`, `cuda`, `cpu`, `mps`, or `cuda:0` |
| `-v`, `--version` | `v2.0.2` | XTTS model version or local folder name |
| `-sf`, `--speaker_folder` | `speakers` | Speaker samples directory |
| `-o`, `--output` | `output` | Output directory for audio & batch ZIPs |
| `-m`, `--models-dir` | `models` | Models directory |
| `--vram-profile` | `None` | Hardware preset: `8gb`, `12gb`, or `24gb` |
| `--lowvram` | `False` | Offload model to RAM between requests |
| `--deepspeed` | `False` | Enable optional DeepSpeed acceleration |
| `--rvc` | `False` | Enable RVC & OpenVoice voice conversion plugin |
| `--resemble` | `False` | Enable Resemble Enhance plugin |
| `--translate` | `False` | Enable Audio Translate plugin |
| `--no-browser` | `False` | Do not auto-open browser on startup |

---

## REST API (`/api/v2/*`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v2/health` | Service status, GPU VRAM telemetry, active model, and enabled `capabilities` |
| `GET` / `POST` | `/api/v2/voices` | List voices or upload a new voice sample |
| `GET` / `DELETE` | `/api/v2/voices/{id}/sample` · `/api/v2/voices/{id}` | Preview or delete a voice |
| `POST` | `/api/v2/tts/synthesize` | Synthesize speech and return `AudioTrack` + waveform peaks |
| `POST` | `/api/v2/tts/stream` | Stream real-time 16-bit PCM WAV audio |
| `GET` | `/api/v2/history` · `/api/v2/tts/history` | List generated takes |
| `POST` | `/api/v2/batch/start` · `/api/v2/jobs/batch` | Start a `.txt`/`.srt`/`.ass` batch job (SSE progress + ZIP download) |
| `GET` / `POST` / `DELETE` | `/api/v2/models` · `/{id}/activate` · `/import` | Manage, switch, import, and delete XTTS models |
| `POST` | `/api/v2/tools/{rvc,openvoice,resemble,translate}` | Run optional audio post-processing / conversion plugins |

Interactive OpenAPI docs are available at `http://127.0.0.1:8010/docs`.

---

## License

MIT License — see [LICENSE](LICENSE).
