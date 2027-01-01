"""Application state, GPU telemetry, waveform peak extraction, and language detection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import wave

import numpy as np

from server.plugins import detect_capabilities
from server.schemas import AudioTrack, BatchJob, Capabilities, GpuInfo
from xtts_core.config import EngineConfig
from xtts_core.engine import XttsEngine
from xtts_core.text import SUPPORTED_LANGUAGES, normalize_language

BUILTIN_SPEAKERS = frozenset({"calm_female", "female", "male"})
DEFAULT_MODEL_LANGUAGES = sorted(SUPPORTED_LANGUAGES)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_language(text: str, requested: str = "auto") -> str:
    """Resolve 'auto' language via langid (with Cyrillic/Latin heuristic fallback)."""
    raw = (requested or "auto").strip().lower()
    if raw and raw != "auto":
        try:
            return normalize_language(raw)
        except ValueError:
            return "en"

    try:
        import langid

        code, _ = langid.classify(text)
        normalized = normalize_language(code)
        if normalized in SUPPORTED_LANGUAGES:
            return normalized
    except Exception:
        pass

    if any("\u0400" <= ch <= "\u04ff" for ch in text):
        return "ru"
    return "en"


def get_gpu_info() -> GpuInfo:
    """Query CUDA GPU availability and VRAM usage without crashing on CPU-only hosts."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            used_gb = round((total_b - free_b) / (1024**3), 2)
            total_gb = round(total_b / (1024**3), 2)
            return GpuInfo(
                available=True,
                name=props.name,
                vram_used_gb=used_gb,
                vram_total_gb=total_gb,
                cuda_version=torch.version.cuda,
            )
    except Exception:
        pass
    return GpuInfo(available=False, name="CPU", vram_used_gb=0.0, vram_total_gb=0.0, cuda_version=None)


def compute_waveform_peaks(wav_source: np.ndarray | Path, bars: int = 48) -> list[float]:
    """Compute normalized [0.05..1.0] amplitude peaks for the Studio waveform player."""
    try:
        if isinstance(wav_source, Path):
            with wave.open(str(wav_source), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            samples = np.asarray(wav_source, dtype=np.float32).reshape(-1)

        if samples.size == 0:
            return [0.15] * bars

        chunks = np.array_split(np.abs(samples), bars)
        raw_peaks = [float(np.max(c)) if c.size else 0.0 for c in chunks]
        peak_max = max(raw_peaks) or 1.0
        return [round(max(0.05, min(1.0, p / peak_max)), 3) for p in raw_peaks]
    except Exception:
        return [0.2] * bars


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**3), 2)


class AppState:
    """Mutable runtime container shared across FastAPI routes."""

    def __init__(
        self,
        *,
        engine: XttsEngine | None = None,
        engine_config: EngineConfig | None = None,
        base_dir: Path | str = ".",
        output_dir: Path | str = "output",
        auto_load_model: bool = True,
        rvc_enabled: bool = False,
        resemble_enabled: bool = False,
        translate_enabled: bool = False,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_dir = self.output_dir / "batch"
        self.batch_dir.mkdir(parents=True, exist_ok=True)
        self.tools_dir = self.output_dir / "tools"
        self.tools_dir.mkdir(parents=True, exist_ok=True)

        self.auto_load_model = auto_load_model
        self.engine = engine or XttsEngine(engine_config or EngineConfig())
        self.capabilities: Capabilities = detect_capabilities(
            self.base_dir,
            rvc_flag=rvc_enabled,
            resemble_flag=resemble_enabled,
            translate_flag=translate_enabled,
        )

        self._lock = threading.RLock()
        self._history_file = self.output_dir / "history.json"
        self.history: list[AudioTrack] = self._load_history()
        self.batch_jobs: dict[str, BatchJob] = {}
        self.batch_cancel_events: dict[str, threading.Event] = {}

    def _load_history(self) -> list[AudioTrack]:
        if not self._history_file.is_file():
            return []
        try:
            raw = json.loads(self._history_file.read_text(encoding="utf-8"))
            return [AudioTrack.model_validate(item) for item in raw]
        except Exception:
            return []

    def _save_history(self) -> None:
        try:
            payload = [t.model_dump(mode="json") for t in self.history[:200]]
            self._history_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def add_history(self, track: AudioTrack) -> None:
        with self._lock:
            self.history.insert(0, track)
            self.history = self.history[:200]
            self._save_history()

    def delete_history(self, track_id: str) -> bool:
        with self._lock:
            before = len(self.history)
            self.history = [t for t in self.history if t.id != track_id]
            if len(self.history) < before:
                self._save_history()
                return True
            return False

    def ensure_engine_loaded(self) -> None:
        if not self.engine.is_loaded:
            self.engine.load()
