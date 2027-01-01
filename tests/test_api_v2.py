"""Integration tests for XTTS-WebUI v2.0.0 FastAPI endpoints and embedded SPA."""

from __future__ import annotations

import io
from pathlib import Path
import time
import wave
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pytest

from server.api import create_app
from server.state import AppState
from xtts_core.backends.base import SynthesisResult, TTSBackend, VoiceLatents
from xtts_core.config import EngineConfig, SynthesisConfig
from xtts_core.engine import XttsEngine


def _make_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 24000) -> bytes:
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 0.25 * 32767.0).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


class FakeBackend(TTSBackend):
    """Lightweight deterministic TTSBackend mock for fast API tests."""

    def __init__(self) -> None:
        self._loaded = False
        self._model_id: str | None = None
        self._device = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_id(self) -> str | None:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    def load(self, model_dir: Path, *, model_id: str) -> None:
        self._loaded = True
        self._model_id = model_id

    def unload(self) -> None:
        self._loaded = False
        self._model_id = None

    def to_device(self, device: str) -> None:
        self._device = device

    def get_latents(self, wav_paths, config: SynthesisConfig) -> VoiceLatents:
        return VoiceLatents(
            gpt_cond_latent=np.zeros((1, 8), dtype=np.float32),
            speaker_embedding=np.ones((1, 8), dtype=np.float32),
        )

    def synthesize(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> SynthesisResult:
        wav = np.linspace(-0.2, 0.2, 12000, dtype=np.float32)
        return SynthesisResult(wav=wav, sample_rate=config.sample_rate)

    def stream(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ):
        for _ in range(3):
            yield np.full(2400, 0.1, dtype=np.float32)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.delenv("RVC_ENABLED", raising=False)
    monkeypatch.delenv("RESEMBLE_ENABLED", raising=False)
    monkeypatch.delenv("TRANSLATE_ENABLED", raising=False)

    models_dir = tmp_path / "models"
    for ver in ("v2.0.2", "v2.0.3"):
        mdir = models_dir / ver
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "config.json").write_text("{}", encoding="utf-8")
        (mdir / "model.pth").write_bytes(b"weights")
        (mdir / "vocab.json").write_text("{}", encoding="utf-8")
        (mdir / "speakers_xtts.pth").write_bytes(b"speakers")

    speakers_dir = tmp_path / "speakers"
    speakers_dir.mkdir(parents=True, exist_ok=True)
    (speakers_dir / "female.wav").write_bytes(_make_wav_bytes(0.8))

    output_dir = tmp_path / "output"
    cfg = EngineConfig(
        model_dir=models_dir,
        speakers_dir=speakers_dir,
        model_version="v2.0.2",
        device="cpu",
        auto_download=False,
    )
    engine = XttsEngine(cfg, backend=FakeBackend())
    engine.load("v2.0.2")

    repo_root = Path(__file__).resolve().parent.parent
    state = AppState(
        engine=engine,
        base_dir=tmp_path,
        output_dir=output_dir,
        auto_load_model=False,
        rvc_enabled=False,
        resemble_enabled=False,
        translate_enabled=False,
    )
    app = create_app(state, static_dir=repo_root / "web" / "dist")
    with TestClient(app) as tc:
        yield tc


def test_spa_root_serves_index_html(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "<div id=\"root\">" in res.text or "XTTS" in res.text


def test_health_endpoint_and_capabilities(client: TestClient):
    res = client.get("/api/v2/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["version"] == "2.0.0"
    assert data["mode"] == "webui"
    assert data["active_model"] == "v2.0.2"
    assert data["capabilities"]["tts"] is True
    assert data["capabilities"]["streaming"] is True
    assert data["capabilities"]["batch"] is True
    assert data["capabilities"]["subtitles"] is True
    assert "rvc" in data["capabilities"]
    assert "openvoice" in data["capabilities"]
    assert "resemble" in data["capabilities"]
    assert "translate" in data["capabilities"]


def test_models_list_activate_import_and_delete(client: TestClient):
    res = client.get("/api/v2/models")
    assert res.status_code == 200
    models = res.json()
    ids = [m["id"] for m in models]
    assert "v2.0.2" in ids
    assert "v2.0.3" in ids
    assert next(m for m in models if m["id"] == "v2.0.2")["active"] is True

    # Activate v2.0.3
    act = client.post("/api/v2/models/v2.0.3/activate")
    assert act.status_code == 200
    assert act.json()["active_model"] == "v2.0.3"

    # Import custom model zip
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("config.json", "{}")
        zf.writestr("model.pth", b"ft-weights")
        zf.writestr("vocab.json", "{}")
    imp = client.post(
        "/api/v2/models/import",
        files={"file": ("my_custom_ft.zip", buf.getvalue(), "application/zip")},
    )
    assert imp.status_code == 200
    imported = imp.json()
    assert imported["id"] == "my_custom_ft"
    assert imported["kind"] == "finetuned"

    # Delete custom model
    dl = client.delete("/api/v2/models/my_custom_ft")
    assert dl.status_code == 200


def test_voices_list_upload_preview_delete(client: TestClient):
    res = client.get("/api/v2/voices")
    assert res.status_code == 200
    voices = res.json()
    assert any(v["id"] == "female" for v in voices)

    # Preview sample
    sample = client.get("/api/v2/voices/female/sample")
    assert sample.status_code == 200
    assert sample.content[:4] == b"RIFF"

    # Upload new voice
    up = client.post(
        "/api/v2/voices",
        files={"file": ("narrator.wav", _make_wav_bytes(0.7), "audio/wav")},
        data={"name": "Studio Narrator", "language": "en"},
    )
    assert up.status_code == 200
    created = up.json()
    assert created["id"] == "Studio_Narrator"
    assert created["sample_url"] == "/api/v2/voices/Studio_Narrator/sample"

    # Delete uploaded voice
    deleted = client.delete(f"/api/v2/voices/{created['id']}")
    assert deleted.status_code == 200


def test_tts_synthesize_stream_and_history(client: TestClient):
    payload = {
        "text": "Hello from XTTS-WebUI version two!",
        "voice_id": "female",
        "language": "auto",
        "speed": 1.0,
        "temperature": 0.75,
        "top_k": 50,
        "top_p": 0.85,
        "repetition_penalty": 5.0,
        "length_penalty": 1.0,
        "enable_text_splitting": True,
        "postprocess": {"denoise": False, "resemble": False, "rvc": False},
    }
    res = client.post("/api/v2/tts/synthesize", json=payload)
    assert res.status_code == 200
    track = res.json()
    assert track["voice_id"] == "female"
    assert track["audio_url"].startswith("/api/v2/audio/")
    assert len(track["peaks"]) == 48

    # Audio URL is downloadable
    audio_res = client.get(track["audio_url"])
    assert audio_res.status_code == 200
    assert audio_res.content[:4] == b"RIFF"

    # History endpoints (both /api/v2/history and /api/v2/tts/history)
    hist1 = client.get("/api/v2/history")
    hist2 = client.get("/api/v2/tts/history")
    assert hist1.status_code == 200 and hist2.status_code == 200
    assert hist1.json()[0]["id"] == track["id"]
    assert hist2.json()[0]["id"] == track["id"]

    # Streaming endpoint
    stream_res = client.post("/api/v2/tts/stream", json=payload)
    assert stream_res.status_code == 200
    assert "audio/wav" in stream_res.headers["content-type"]
    assert stream_res.content[:4] == b"RIFF"
    assert len(stream_res.content) > 44


def test_batch_job_subtitles_and_zip(client: TestClient):
    srt_content = (
        "1\n00:00:00,200 --> 00:00:01,500\nFirst subtitle line.\n\n"
        "2\n00:00:01,800 --> 00:00:03,000\nSecond subtitle line.\n"
    )
    res = client.post(
        "/api/v2/jobs/batch",
        json={
            "voice_id": "female",
            "language": "en",
            "sync_subtitles": True,
            "items": [
                {
                    "id": "item-1",
                    "filename": "episode1.srt",
                    "format": "srt",
                    "segments": 2,
                    "content": srt_content,
                }
            ],
        },
    )
    assert res.status_code == 200
    job_id = res.json()["job_id"]

    # Wait briefly for background batch thread to complete
    final = None
    for _ in range(40):
        status_res = client.get(f"/api/v2/jobs/batch/{job_id}")
        assert status_res.status_code == 200
        final = status_res.json()
        if final["status"] in ("completed", "error"):
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "completed"
    assert final["items"][0]["status"] == "done"
    assert final["zip_url"] == f"/api/v2/batch/{job_id}/zip"

    zip_res = client.get(final["zip_url"])
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        assert "episode1.wav" in zf.namelist()


def test_disabled_optional_plugin_returns_501(client: TestClient):
    res = client.post(
        "/api/v2/tools/rvc",
        json={"source_file": "female.wav", "model": "demo"},
    )
    assert res.status_code == 501
