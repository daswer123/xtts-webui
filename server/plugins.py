"""Optional plugins for XTTS-WebUI v2: Voice2Voice (RVC/OpenVoice), Resemble Enhance, Audio Translate."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

from loguru import logger

from server.schemas import Capabilities, PostProcessConfig
from xtts_core.config import SynthesisConfig


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _rvc_venv_available(base_dir: Path) -> bool:
    for candidate in (
        base_dir / "venv" / "rvc_venv" / "bin" / "python",
        base_dir / "venv" / "rvc_venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file():
            return True
    return False


def detect_capabilities(
    base_dir: Path,
    *,
    rvc_flag: bool = False,
    resemble_flag: bool = False,
    translate_flag: bool = False,
) -> Capabilities:
    """Detect enabled & installed optional plugin capabilities."""
    rvc_env = os.getenv("RVC_ENABLED", "false").strip().lower() == "true"
    resemble_env = os.getenv("RESEMBLE_ENABLED", "false").strip().lower() == "true"
    translate_env = os.getenv("TRANSLATE_ENABLED", "false").strip().lower() == "true"

    has_rvc_runtime = _module_available("rvc_python") or _rvc_venv_available(base_dir)
    has_openvoice_runtime = _module_available("openvoice_cli") or _rvc_venv_available(base_dir)
    has_resemble_code = (base_dir / "scripts" / "resemble_enhance" / "inference.py").is_file()
    has_translate_runtime = _module_available("translators") or _module_available("faster_whisper")

    rvc_enabled = rvc_flag or rvc_env or has_rvc_runtime
    openvoice_enabled = rvc_flag or rvc_env or has_openvoice_runtime
    resemble_enabled = resemble_flag or resemble_env or (has_resemble_code and _module_available("torch"))
    translate_enabled = translate_flag or translate_env or has_translate_runtime

    return Capabilities(
        tts=True,
        streaming=True,
        batch=True,
        subtitles=True,
        rvc=rvc_enabled,
        openvoice=openvoice_enabled,
        resemble=resemble_enabled,
        translate=translate_enabled,
        finetune=False,
    )


def apply_postprocess(
    wav_path: Path,
    postprocess: PostProcessConfig,
    *,
    base_dir: Path,
    capabilities: Capabilities,
) -> Path:
    """Optionally run denoise / Resemble Enhance / RVC post-processing on a synthesized WAV."""
    current = wav_path

    if postprocess.denoise and _module_available("noisereduce") and _module_available("soundfile"):
        try:
            import noisereduce
            import soundfile as sf

            audio, sr = sf.read(str(current))
            reduced = noisereduce.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.75)
            denoised_path = current.with_name(f"{current.stem}_denoise.wav")
            sf.write(str(denoised_path), reduced, sr)
            current = denoised_path
        except Exception as exc:
            logger.warning(f"Denoise post-processing skipped: {exc}")

    if postprocess.resemble and capabilities.resemble:
        try:
            resemble_out = current.with_name(f"{current.stem}_resemble.wav")
            run_resemble_enhance(current, resemble_out, denoise_only=False)
            if resemble_out.is_file():
                current = resemble_out
        except Exception as exc:
            logger.warning(f"Resemble Enhance post-processing skipped: {exc}")

    if postprocess.rvc and capabilities.rvc and postprocess.rvc_model:
        try:
            rvc_out = current.with_name(f"{current.stem}_rvc.wav")
            run_rvc_conversion(
                base_dir=base_dir,
                input_path=current,
                output_path=rvc_out,
                model_name=postprocess.rvc_model,
                pitch=postprocess.rvc_pitch,
            )
            if rvc_out.is_file():
                current = rvc_out
        except Exception as exc:
            logger.warning(f"RVC post-processing skipped: {exc}")

    return current


def run_rvc_conversion(
    *,
    base_dir: Path,
    input_path: Path,
    output_path: Path,
    model_name: str,
    pitch: int = 0,
    index_rate: float = 0.75,
    f0_method: str = "rmvpe",
    protect_voiceless: float = 0.33,
) -> Path:
    """Convert audio via RVC plugin (scripts/voice2voice.py)."""
    from scripts import voice2voice

    found = voice2voice.find_rvc_model_by_name(base_dir, model_name)
    if found is None:
        raise FileNotFoundError(
            f"RVC model {model_name!r} not found under {base_dir / 'voice2voice' / 'rvc'}."
        )
    model_path, index_path = found
    ok = voice2voice.infer_rvc(
        pitch=pitch,
        index_rate=index_rate,
        protect_voiceless=protect_voiceless,
        method=f0_method,
        index_path=model_path,
        model_path=index_path or "",
        input_path=str(input_path),
        opt_path=str(output_path),
    )
    if not ok or not output_path.is_file():
        raise RuntimeError(
            "RVC conversion failed. Ensure rvc-python is installed (pip install -r requirements-plugins.txt or --rvc)."
        )
    return output_path


def run_openvoice_conversion(
    *,
    base_dir: Path,
    input_path: Path,
    output_path: Path,
    ref_voice: str,
) -> Path:
    """Convert audio timbre via OpenVoice plugin (scripts/voice2voice.py)."""
    from scripts import voice2voice

    ref_path = voice2voice.find_openvoice_ref_by_name(base_dir, ref_voice)
    if ref_path is None:
        candidate = base_dir / "speakers" / f"{ref_voice}.wav"
        if candidate.is_file():
            ref_path = candidate
    if ref_path is None:
        raise FileNotFoundError(f"OpenVoice reference voice {ref_voice!r} not found.")

    ok = voice2voice.infer_openvoice(str(input_path), str(ref_path), str(output_path))
    if not ok or not output_path.is_file():
        raise RuntimeError(
            "OpenVoice conversion failed. Ensure openvoice-cli is installed (pip install -r requirements-plugins.txt or --rvc)."
        )
    return output_path


def run_resemble_enhance(
    input_path: Path,
    output_path: Path,
    *,
    denoise_only: bool = False,
    nfe_steps: int = 64,
    tau: float = 0.5,
) -> Path:
    """Run bundled Resemble Enhance denoiser/enhancer lazily."""
    try:
        import torch
        import torchaudio
        from scripts.resemble_enhance.enhancer.inference import denoise, enhance
    except ImportError as exc:
        raise RuntimeError(
            "Resemble Enhance requires torch, torchaudio, and resemble dependencies."
        ) from exc

    device = "cuda" if torch.cuda.is_available() and os.getenv("DEVICE", "cuda") != "cpu" else "cpu"
    dwav, sr = torchaudio.load(str(input_path))
    dwav = dwav.mean(dim=0)
    if denoise_only:
        wav_out, new_sr = denoise(dwav, sr, device)
    else:
        wav_out, new_sr = enhance(dwav, sr, device, nfe=nfe_steps, solver="midpoint", lambd=0.9, tau=tau)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), wav_out.unsqueeze(0).cpu(), new_sr)
    return output_path


def run_audio_translate(
    *,
    engine: Any,
    input_path: Path,
    output_path: Path,
    source_lang: str = "en",
    target_lang: str = "ru",
    whisper_model: str = "base",
    speaker_voice: str | Path | None = None,
) -> tuple[Path, str, str]:
    """Transcribe source audio, translate text, and synthesize translated speech with XTTS."""
    if not _module_available("faster_whisper"):
        raise RuntimeError(
            "Audio Translate requires 'faster-whisper'. Install optional plugins: pip install -r requirements-plugins.txt"
        )
    if not _module_available("translators"):
        raise RuntimeError(
            "Audio Translate requires 'translators'. Install optional plugins: pip install -r requirements-plugins.txt"
        )

    from faster_whisper import WhisperModel
    import translators as ts

    os.environ.setdefault("translators_default_region", "EN")
    device = "cuda" if os.getenv("DEVICE", "cpu") != "cpu" else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    model = WhisperModel(whisper_model, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        str(input_path),
        language=None if source_lang == "auto" else source_lang,
    )
    transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if not transcript:
        raise ValueError("No speech detected in source audio.")

    translated = str(
        ts.translate_text(
            query_text=transcript,
            translator="google",
            from_language="auto" if source_lang == "auto" else source_lang,
            to_language=target_lang,
        )
    ).strip()

    ref = speaker_voice if speaker_voice is not None else input_path
    cfg = SynthesisConfig(language=target_lang)
    engine.synthesize(translated, ref, cfg, output_path=output_path)
    return output_path, transcript, translated
