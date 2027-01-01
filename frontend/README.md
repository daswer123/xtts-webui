# XTTS Studio UI

A lightweight, dark-first studio SPA frontend for **XTTS WebUI v2** and **XTTS Finetune WebUI v2** — built with **React 19 + TypeScript + Vite + Tailwind CSS v4**, replacing Gradio with zero Node.js runtime required for end users.

![Studio View](docs/assets/studio.png)

## Features

- **Studio (Text2Voice):** script editor with live character/word/duration counter, `Ctrl+Enter` shortcut, `.txt` drag-and-drop, searchable voice library with 1-click preview, built-in & custom voices, drag-and-drop audio upload (`WAV / MP3 / FLAC`), microphone recording, collapsible right-hand synthesis panel (`Speed`, `Temperature`, `Top-K`, `Top-P`, `Repetition/Length penalty`, auto language detection, `Natural / Expressive / Stable` presets, post-processing toggles `Denoise / Resemble / RVC`), sticky waveform audio player with streaming indicator, and generation history feed.
- **Batch & Subtitles:** multi-file `.txt` / `.srt` / `.ass` queue, subtitle timecode sync toggle, live per-file SSE progress, Cancel/Retry controls, and 1-click ZIP export.
- **Voice2Voice & Tools:** modular tabs for **RVC / OpenVoice**, **Resemble Enhance**, and **Audio Translate**, dynamically gated by `/api/v2/health` capabilities.
- **Models Manager:** base and fine-tuned checkpoints, disk size, 1-click activation, and `.zip` import from Finetune.
- **Finetune Mode (3-step Wizard):** seamless `mode: "webui" | "finetune"` switching:
  1. **Dataset Prep** — drag-and-drop raw audio, language & Whisper model selection, live SSE progress, segmented clips preview, `dataset.zip` download.
  2. **Train & Optimize** — `8 / 12 / 24 GB` VRAM presets, epoch/batch/grad-accumulation sliders, live SVG `train_loss / eval_loss` chart, GPU/VRAM telemetry, live training console, Stop & 1-click Optimize.
  3. **Test & Export** — audition fine-tuned checkpoint, export `.zip` or install directly into `models/`.
- **Bilingual UI:** instant `EN / RU` language switcher in the header.
- **Built-in Demo / Mock Mode:** opens immediately without a running backend (`VITE_MOCK_API=1` or automatic fallback when `/api/v2/health` is unreachable), with synthesized playable WAV audio and interactive SSE simulation.

| Batch & Subtitles | Finetune Wizard |
| --- | --- |
| ![Batch View](docs/assets/batch.png) | ![Finetune View](docs/assets/finetune.png) |

## Serving from FastAPI (Zero Node.js for End Users)

Build once and serve `dist/` directly from your FastAPI backend:

```python
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

app = FastAPI()
# Mount your /api/v2/* routers first...

DIST_DIR = Path(__file__).parent / "xtts-studio-ui" / "dist"
app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="studio-ui")
```

## REST & SSE Contract (`/api/v2/*`)

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/v2/health` | `GET` | Version, `mode` (`webui` \| `finetune`), active model, GPU/VRAM info, and `capabilities` flags |
| `/api/v2/voices` | `GET`, `POST` | List built-in/custom voices or upload a new reference sample |
| `/api/v2/voices/{id}` | `DELETE` | Remove a custom voice |
| `/api/v2/tts/synthesize` | `POST` | Synthesize text and return track metadata + audio URL |
| `/api/v2/tts/stream` | `POST` | Stream synthesized audio bytes |
| `/api/v2/tts/history` | `GET` | Recent synthesis takes |
| `/api/v2/batch/start` | `POST` | Create a `.txt` / `.srt` / `.ass` batch job |
| `/api/v2/batch/{job_id}/events` | `GET (SSE)` | Live per-file progress and ZIP URL |
| `/api/v2/tools/{rvc\|openvoice\|resemble\|translate}` | `POST` | Run modular audio tools |
| `/api/v2/models` | `GET` | List base and fine-tuned models |
| `/api/v2/models/{id}/activate` | `POST` | Switch active XTTS checkpoint |
| `/api/v2/models/import` | `POST` | Import fine-tuned `.zip` archive |
| `/api/v2/finetune/dataset` & `.../events` | `POST` / `SSE` | Dataset segmentation & Whisper alignment |
| `/api/v2/finetune/train` & `.../events` | `POST` / `SSE` | Fine-tuning job with live loss metrics & logs |
| `/api/v2/finetune/optimize` | `POST` | Prune optimizer states & compact checkpoint |
| `/api/v2/finetune/export` | `POST` | Export `.zip` or install directly to `models/` |

## Development

```bash
npm install
npm run dev          # Dev server with /api proxy → http://127.0.0.1:8010
npm run typecheck    # TypeScript strict check
npm run build        # Production bundle → dist/
VITE_MOCK_API=1 npm run preview
```

## License

MIT — see [LICENSE](LICENSE).
