<div align="center">

# XTTS-WebUI

**Voice cloning, batch dubbing, audio translation, and neural voice post-processing — all in one local Gradio studio.**

**English** | [Русский](README.ru.md) | [Português](README_pt-BR.md)

![Python](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%20--%202.8%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4.43%2B-FF7C00)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Maintenance%20%2F%20Community-blue)

<br>

![XTTS-WebUI Interface](https://github.com/daswer123/xtts-webui/assets/22278673/89eb50c5-9a1e-41cf-8ae9-b734761716a6)

</div>

> **Project status:** XTTS-WebUI is in **maintenance / community-supported mode**. Compatibility with Python 3.10–3.12, PyTorch 2.6+ (including RTX 50xx / CUDA 12.8), and modern `coqui-tts` / `gradio` is kept working, while new major features are not planned.
>
> **Want to fine-tune an XTTS voice?** The built-in Train tab is disabled — use the dedicated [xtts-finetune-webui](https://github.com/daswer123/xtts-finetune-webui) and drop the resulting model folder into `models/`.

---

| | | |
| :--- | :--- | :--- |
| **[🎙️ Voice Cloning & Batch](#what-you-can-do)**<br>17 languages, multi-sample refs, `.txt` and `.srt`/`.ass` dubbing | **[🌍 Audio Translation](#what-you-can-do)**<br>Transcribe, translate, and re-voice while keeping the speaker | **[🎛️ Neural Post-Processing](#voice-conversion--enhancement)**<br>Chain RVC, OpenVoice, and Resemble Enhance in one click |
| **[⚡ Quick Install](#installation)**<br>Windows, Linux, RTX 50xx (CUDA 12.8), CPU, Docker & Colab | **[🔌 Offline & Low VRAM](#compatibility--tips)**<br>Starts offline after model download, works on 6 GB GPU or CPU | **[🛠️ CLI Flags](#cli-arguments)**<br>Full control over host, port, device, models, and extensions |

---

## What You Can Do

### Clone any voice in seconds — or dub an entire book
Drop a short clean sample (or a whole folder of samples for stronger likeness), pick one of 17 languages, and generate. Need more than one line? Switch to **Batch** for folders of `.txt` files or **Subtitles** for `.srt`/`.ass` files with optional timing sync.

### Translate speech without losing the speaker
Upload an audio clip in one language and get it back in another — WhisperX transcribes it, a translator converts the script (with an optional edit step before voicing), and XTTS speaks it back in the original speaker's voice alongside generated `.srt`/`.ass` subtitles.

### Voice Conversion & Enhancement
XTTS output can flow straight through extra neural stages — or you can run them standalone in the **Voice2Voice** and **Tools** tabs:
- **RVC** — convert the synthesized voice to any custom `.pth` (+ optional `.index`) RVC model (`--rvc`)
- **OpenVoice** — tone-color transfer onto a reference sample (`--rvc`)
- **Resemble Enhance** — neural denoising and studio-grade upscaling of reference or output audio
- **Audio cleanup** — noise reduction, EQ, compressor, and silence trimming built in

### Everything else you expect (yes, it's in here too)
| | | | |
| :--- | :--- | :--- | :--- |
| 17 XTTSv2 languages | Built-in Coqui studio voices | Custom fine-tuned models | Multi-sample speaker folders |
| Auto language detection | Speed / temperature / top-k / top-p | Low-VRAM offload mode | Waveform video export |
| Optional DeepSpeed boost | EN / RU / PT-BR interface | Isolated RVC/OpenVoice venv | Works completely offline |

---

## Installation

**Requirements:**
- **Python 3.10, 3.11, or 3.12**
- **FFmpeg** available in `PATH`
- **NVIDIA GPU (6 GB+ VRAM recommended)** for fast generation, or **CPU** (`--device cpu`)

### Windows (recommended)
1. Clone or download this repository.
2. Run `install.bat` (creates `venv`, installs PyTorch CUDA 12.4 + dependencies).
3. Launch with `start_xtts_webui.bat` (or pass extra flags, e.g. `start_xtts_webui.bat --rvc --lowvram`).

> **Portable Windows build (legacy CUDA 11.8 / RTX 20xx–40xx):** [Download from Hugging Face](https://huggingface.co/daswer123/xtts_portable/resolve/main/xtts-webui-v1_0-portable.zip?download=true). For RTX 50xx (Blackwell / CUDA 12.8), use the standard install below.

### Linux
```bash
git clone https://github.com/daswer123/xtts-webui
cd xtts-webui
./install.sh
./start_xtts_webui.sh
```
Override the PyTorch index if needed (e.g. RTX 50xx or CPU):
```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./install.sh
# or CPU only:
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu ./install.sh
```

### Manual install (Windows / Linux / RTX 50xx / CPU)
```bash
git clone https://github.com/daswer123/xtts-webui
cd xtts-webui
python3 -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows:     venv\Scripts\activate

pip install --upgrade pip

# 1. Install PyTorch matching your hardware:
# CUDA 12.4 (RTX 20xx/30xx/40xx):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# CUDA 12.8 (RTX 50xx / Blackwell):
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
# CPU only:
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2. Install WebUI dependencies:
pip install -r requirements.txt

# 3. Run:
python app.py
```

### Docker
No prebuilt image is published, but running in an NVIDIA PyTorch container is straightforward:
```bash
docker run --gpus all -it --rm -p 8010:8010 \
  -v "$PWD":/workspace -w /workspace \
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  bash -c "apt-get update && apt-get install -y ffmpeg && pip install -r requirements.txt && python app.py -hs 0.0.0.0 -p 8010 --no-browser"
```

### Google Colab
Launch directly in your browser via [Google Colab](https://colab.research.google.com/drive/1MrzAYgANm6u79rCCQQqBSoelYGiJ1qYL).

---

## Compatibility & Tips

- **PyTorch 2.6+ (`weights_only`):** Built-in compatibility shim automatically handles legacy XTTS-v2, Resemble Enhance, and WhisperX checkpoints on PyTorch 2.6 / 2.7 / 2.8+.
- **Python 3.10–3.12:** Uses maintained `coqui-tts`, `gradio>=4.43,<5`, `rvc-python>=0.2.0`, and `openvoice-cli>=0.0.6`.
- **Offline mode:** After XTTS weights are downloaded once into `models/`, the WebUI starts and generates **completely offline** — Silero and online translators are loaded lazily only when explicitly used.
- **DeepSpeed is optional:** Pass `--deepspeed` only if you want DeepSpeed acceleration (prebuilt Windows wheels exist for Python 3.10–3.11 + CUDA 11.8; on newer setups standard PyTorch inference works cleanly without it).
- **CPU mode:** Run `python app.py --device cpu`.
- **Using fine-tuned models:** Put your folder containing `config.json`, `model.pth`, `vocab.json` (and optional `speakers_xtts.pth`) inside `models/<your_model_name>/`, then pick it from the top dropdown or launch with `-v <your_model_name>`.
- **RVC / OpenVoice models:** Start with `--rvc`. Place each RVC model in its own subfolder `voice2voice/rvc/<model_name>/` (`.pth` + optional `.index`), and OpenVoice reference clips in `voice2voice/openVoice/`.

---

## CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `-hs`, `--host` | `127.0.0.1` | Host address to bind |
| `-p`, `--port` | `8010` | Port to listen on |
| `-d`, `--device` | `cuda` | Device to use (`cuda` or `cpu`) |
| `-sf`, `--speaker_folder` | `speakers/` | Directory with reference speaker samples |
| `-o`, `--output` | `output/` | Directory for generated audio |
| `-l`, `--language` | `Auto` | UI language (`Auto`, `en_US`, `ru_RU`, `pt_BR`) |
| `-ms`, `--model-source` | `local` | `local` (full parameter control) or `api` |
| `-v`, `--version` | `v2.0.2` | XTTS version (`v2.0.2`, `v2.0.3`, `main`) or custom folder name in `models/` |
| `--lowvram` | `False` | Offload model to RAM when idle |
| `--deepspeed` | `False` | Enable optional DeepSpeed acceleration |
| `--rvc` | `False` | Enable RVC & OpenVoice post-processing tabs (isolated `venv/rvc_venv`) |
| `--share` | `False` | Create a public Gradio share link |
| `--no-browser` | `False` | Do not auto-open the browser on launch |

---

## License

MIT — see [LICENSE](LICENSE).
