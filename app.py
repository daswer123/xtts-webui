"""Unified CLI entry point for XTTS-WebUI v2.0.0 (FastAPI + embedded SPA + xtts-core)."""

from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser

from loguru import logger

from server.api import create_app
from server.state import AppState
from xtts_core.compat import patch_torch_load
from xtts_core.config import EngineConfig


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Run XTTS-WebUI v2.0.0 (FastAPI + Studio SPA + xtts-core).")
    parser.add_argument("-hs", "--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("-p", "--port", default=8010, type=int, help="Port to bind (default: 8010)")
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        type=str,
        help="Compute device: auto, cuda, cpu, mps, or cuda:0",
    )
    parser.add_argument(
        "-sf",
        "--speaker_folder",
        default="speakers",
        type=str,
        help="Directory containing speaker voice samples",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output",
        type=str,
        help="Output directory for generated audio and batch exports",
    )
    parser.add_argument(
        "-m",
        "--models-dir",
        default="models",
        type=str,
        help="Directory for XTTS model checkpoints",
    )
    parser.add_argument(
        "-v",
        "--version",
        default="v2.0.2",
        type=str,
        help="XTTS model version or local model folder name (default: v2.0.2)",
    )
    parser.add_argument(
        "--vram-profile",
        default=None,
        choices=["8gb", "12gb", "24gb"],
        help="Optional hardware VRAM preset (8gb, 12gb, 24gb)",
    )
    parser.add_argument(
        "--lowvram",
        action="store_true",
        help="Offload model to RAM when idle to save GPU VRAM",
    )
    parser.add_argument(
        "--deepspeed",
        action="store_true",
        help="Enable DeepSpeed acceleration (optional, requires deepspeed installed)",
    )
    parser.add_argument(
        "--rvc",
        action="store_true",
        help="Enable RVC & OpenVoice voice conversion plugins",
    )
    parser.add_argument(
        "--resemble",
        action="store_true",
        help="Enable Resemble Enhance audio denoising/enhancement plugin",
    )
    parser.add_argument(
        "--translate",
        action="store_true",
        help="Enable Audio Translate (Whisper + translator + XTTS) plugin",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the WebUI in a browser on startup",
    )
    return parser


def apply_args_to_env(args) -> None:
    os.environ["DEVICE"] = args.device
    os.environ["OUTPUT"] = args.output
    os.environ["SPEAKER"] = args.speaker_folder
    os.environ["BASE_URL"] = f"http://{args.host}:{args.port}"
    os.environ["LOWVRAM_MODE"] = str(args.lowvram).lower()
    os.environ["DEEPSPEED"] = str(args.deepspeed).lower()
    os.environ["MODEL_VERSION"] = args.version
    os.environ["RVC_ENABLED"] = str(args.rvc).lower()
    os.environ["RESEMBLE_ENABLED"] = str(args.resemble).lower()
    os.environ["TRANSLATE_ENABLED"] = str(args.translate).lower()


def build_engine_config(args) -> EngineConfig:
    overrides = {
        "model_dir": Path(args.models_dir),
        "speakers_dir": Path(args.speaker_folder),
        "model_version": args.version,
        "device": args.device,
        "use_deepspeed": args.deepspeed,
    }
    if args.vram_profile:
        cfg = EngineConfig.from_vram_profile(args.vram_profile, **overrides)
        if args.lowvram:
            cfg.lowvram = True
        return cfg
    return EngineConfig(lowvram=args.lowvram, **overrides)


def _open_browser_later(url: str, delay_sec: float = 1.5) -> None:
    def _runner():
        time.sleep(delay_sec)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_runner, daemon=True, name="xtts-open-browser").start()


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_args_to_env(args)

    # Enable PyTorch 2.6+ compatibility for XTTS/RVC/Resemble checkpoints
    patch_torch_load()

    if args.rvc:
        os.makedirs("voice2voice/rvc", exist_ok=True)
        if not os.path.exists("venv/rvc_venv") and os.path.exists("scripts/install_rvc_venv.py"):
            logger.info("Setting up optional RVC / OpenVoice environment...")
            subprocess.run([sys.executable, "scripts/install_rvc_venv.py"], check=False)

    engine_config = build_engine_config(args)
    state = AppState(
        engine_config=engine_config,
        base_dir=Path(__file__).resolve().parent,
        output_dir=Path(args.output),
        auto_load_model=True,
        rvc_enabled=args.rvc,
        resemble_enabled=args.resemble,
        translate_enabled=args.translate,
    )
    fastapi_app = create_app(state)

    url = f"http://{args.host}:{args.port}"
    logger.info(f"Starting XTTS-WebUI v2.0.0 at {url}")
    if not args.no_browser:
        _open_browser_later(url)

    import uvicorn

    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
