"""FastAPI application for XTTS-WebUI v2.0.0 (/api/v2/* + embedded SPA)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any
import uuid
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydub import AudioSegment

from server import __version__
from server.plugins import (
    apply_postprocess,
    run_audio_translate,
    run_openvoice_conversion,
    run_resemble_enhance,
    run_rvc_conversion,
)
from server.schemas import (
    AudioTrack,
    BatchJob,
    BatchStartRequest,
    HealthResponse,
    ModelItem,
    SynthesisParams,
    ToolJobResult,
    ToolName,
    VoiceItem,
)
from server.state import (
    BUILTIN_SPEAKERS,
    DEFAULT_MODEL_LANGUAGES,
    AppState,
    compute_waveform_peaks,
    detect_language,
    dir_size_gb,
    get_gpu_info,
    utc_now_iso,
)
from server.subtitles import build_batch_zip, merge_segments_audio, parse_batch_content
from xtts_core.config import SynthesisConfig
from xtts_core.models import OFFICIAL_MODEL_VERSIONS, normalize_model_version
from xtts_core.voices import (
    InvalidVoiceSampleError,
    get_wav_duration_seconds,
    normalize_voice_id,
    resolve_safe_path,
)

_SAFE_MODEL_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _slugify_name(raw: str, fallback: str = "voice") -> str:
    cleaned = _SAFE_MODEL_RE.sub("_", raw.strip()).strip("._-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned[:64]


def _build_synthesis_config(params: SynthesisParams, resolved_lang: str) -> SynthesisConfig:
    return SynthesisConfig(
        language=resolved_lang,
        temperature=params.temperature,
        length_penalty=params.length_penalty,
        repetition_penalty=params.repetition_penalty,
        top_k=params.top_k,
        top_p=params.top_p,
        speed=params.speed,
        enable_text_splitting=params.enable_text_splitting,
    )


def _voice_item_from_registry(state: AppState, voice_id: str) -> VoiceItem:
    wavs = state.engine.voice_registry.resolve_voice(voice_id, validate=False)
    primary = wavs[0]
    try:
        duration = round(get_wav_duration_seconds(primary), 2)
    except Exception:
        duration = 0.0
    stat = primary.stat()
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime))
    is_builtin = voice_id in BUILTIN_SPEAKERS
    tags = ["builtin"] if is_builtin else ["custom"]
    if len(wavs) > 1:
        tags.append(f"{len(wavs)}-samples")
    return VoiceItem(
        id=voice_id,
        name=voice_id.replace("_", " ").title(),
        kind="builtin" if is_builtin else "custom",
        language="auto",
        duration_sec=duration,
        sample_url=f"/api/v2/voices/{voice_id}/sample",
        tags=tags,
        created_at=created_at,
    )


def _list_model_items(state: AppState) -> list[ModelItem]:
    active_id = state.engine.current_model or state.engine.config.model_version
    local_by_name = {m.name: m for m in state.engine.model_store.list_models()}
    items: list[ModelItem] = []

    for version in ("v2.0.2", "v2.0.3", "main"):
        info = local_by_name.pop(version, None)
        is_local = info is not None and info.is_complete
        size_gb = dir_size_gb(info.path) if info is not None else 1.87
        created_at = (
            info.manifest.created_at
            if info is not None and info.manifest is not None
            else utc_now_iso()
        )
        items.append(
            ModelItem(
                id=version,
                name=f"XTTS {version}",
                version=version,
                kind="base",
                size_gb=size_gb,
                languages=DEFAULT_MODEL_LANGUAGES,
                active=(version == active_id),
                created_at=created_at,
                description=(
                    f"Official Coqui XTTS-v2 checkpoint ({version})"
                    + (" · downloaded" if is_local else " · on-demand download")
                ),
            )
        )

    for name, info in sorted(local_by_name.items()):
        manifest = info.manifest
        langs = (
            [manifest.language]
            if manifest and manifest.language
            else DEFAULT_MODEL_LANGUAGES
        )
        items.append(
            ModelItem(
                id=name,
                name=name,
                version=manifest.base_version if manifest else "custom",
                kind="base" if info.is_official else "finetuned",
                size_gb=dir_size_gb(info.path),
                languages=langs,
                active=(name == active_id),
                created_at=manifest.created_at if manifest else utc_now_iso(),
                description=f"Local XTTS checkpoint in models/{name}",
            )
        )

    return items


def _resolve_tool_source_file(state: AppState, source_file: str | None) -> Path:
    if not source_file:
        raise HTTPException(status_code=400, detail="Missing 'source_file' in tool request.")

    raw = Path(source_file)
    if raw.is_file():
        return raw

    for candidate_root in (state.output_dir, state.engine.voice_registry.speakers_dir, state.base_dir):
        try:
            candidate = resolve_safe_path(candidate_root, source_file)
            if candidate.is_file():
                return candidate
        except ValueError:
            continue

    raise HTTPException(status_code=404, detail=f"Source audio file not found: {source_file}")


def _run_batch_worker(state: AppState, job_id: str, req: BatchStartRequest) -> None:
    job = state.batch_jobs[job_id]
    cancel_event = state.batch_cancel_events[job_id]
    job_dir = state.batch_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    generated_wavs: list[Path] = []

    try:
        state.ensure_engine_loaded()
        job.status = "running"

        for item in job.items:
            if cancel_event.is_set():
                item.status = "cancelled"
                continue

            item.status = "processing"
            item.progress = 5
            try:
                raw_text = item.content if item.content and item.content.strip() else item.filename
                segments = parse_batch_content(raw_text, item.format)
                if not segments:
                    raise ValueError(f"No synthesizable text found in {item.filename}")

                item.segments = len(segments)
                segment_wavs = []
                with tempfile.TemporaryDirectory(prefix="xtts_batch_") as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    for idx, seg in enumerate(segments):
                        if cancel_event.is_set():
                            item.status = "cancelled"
                            break
                        lang = detect_language(seg.text, req.language)
                        cfg = SynthesisConfig(
                            language=lang,
                            speed=req.speed,
                            temperature=req.temperature,
                        )
                        seg_wav = tmp_path / f"seg_{idx:04d}.wav"
                        state.engine.synthesize(seg.text, req.voice_id, cfg, output_path=seg_wav)
                        segment_wavs.append((seg, seg_wav))
                        item.progress = min(95, int(((idx + 1) / len(segments)) * 90) + 5)

                    if cancel_event.is_set():
                        item.status = "cancelled"
                        continue

                    safe_stem = _slugify_name(Path(item.filename).stem, fallback=item.id)
                    out_wav = job_dir / f"{safe_stem}.wav"
                    duration = merge_segments_audio(
                        segment_wavs,
                        out_wav,
                        sync_subtitles=req.sync_subtitles,
                    )
                    generated_wavs.append(out_wav)
                    item.duration_sec = duration
                    item.output_url = f"/api/v2/audio/batch/{job_id}/{out_wav.name}"
                    item.progress = 100
                    item.status = "done"
            except Exception as exc:
                logger.warning(f"Batch item {item.filename} failed: {exc}")
                item.status = "error"
                item.error = str(exc)

        if cancel_event.is_set():
            for remaining in job.items:
                if remaining.status in ("queued", "processing"):
                    remaining.status = "cancelled"
            job.status = "cancelled"
            return

        if generated_wavs:
            zip_path = job_dir / f"batch_{job_id}.zip"
            build_batch_zip(generated_wavs, zip_path)
            job.zip_url = f"/api/v2/batch/{job_id}/zip"

        if any(it.status == "done" for it in job.items):
            job.status = "completed"
        else:
            job.status = "error"
    except Exception as exc:
        logger.exception(f"Batch job {job_id} crashed: {exc}")
        job.status = "error"
        for it in job.items:
            if it.status in ("queued", "processing"):
                it.status = "error"
                it.error = str(exc)


def create_app(
    state: AppState | None = None,
    *,
    static_dir: Path | str | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application with /api/v2/* routes and embedded SPA."""
    app_state = state or AppState()
    resolved_static = (
        Path(static_dir)
        if static_dir is not None
        else (app_state.base_dir / "web" / "dist")
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if app_state.auto_load_model and not app_state.engine.is_loaded:
            try:
                logger.info(
                    f"Loading XTTS model {app_state.engine.config.model_version} "
                    f"(device={app_state.engine.config.device})..."
                )
                app_state.engine.load()
            except Exception as exc:
                logger.warning(f"Deferred model load (will retry on first request): {exc}")
        yield

    app = FastAPI(
        title="XTTS-WebUI",
        version=__version__,
        description="Modern FastAPI + SPA interface for XTTS v2 powered by xtts-core.",
        lifespan=lifespan,
    )
    app.state.xtts = app_state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ Health
    @app.get("/api/v2/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        active_model = app_state.engine.current_model or app_state.engine.config.model_version
        return HealthResponse(
            status="ok",
            version=__version__,
            mode="webui",
            active_model=active_model,
            gpu=get_gpu_info(),
            capabilities=app_state.capabilities,
        )

    # ------------------------------------------------------------------ Voices
    @app.get("/api/v2/voices", response_model=list[VoiceItem])
    async def list_voices() -> list[VoiceItem]:
        voice_ids = app_state.engine.voice_registry.list_voices()
        items: list[VoiceItem] = []
        for vid in voice_ids:
            try:
                items.append(_voice_item_from_registry(app_state, vid))
            except Exception as exc:
                logger.warning(f"Skipping unreadable voice {vid!r}: {exc}")
        return items

    @app.post("/api/v2/voices", response_model=VoiceItem)
    async def upload_voice(
        file: UploadFile = File(...),
        name: str | None = Form(None),
        language: str = Form("auto"),
    ) -> VoiceItem:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded voice file is empty.")

        filename = file.filename or "voice.wav"
        ext = Path(filename).suffix.lower()
        wav_bytes = raw_bytes
        if ext != ".wav" or not (len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF"):
            try:
                seg = AudioSegment.from_file(io.BytesIO(raw_bytes))
                buf = io.BytesIO()
                seg.set_channels(1).set_frame_rate(22050).export(buf, format="wav")
                wav_bytes = buf.getvalue()
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported or unreadable audio file: {exc}",
                ) from exc

        raw_id = name if name and name.strip() else Path(filename).stem
        voice_id = _slugify_name(raw_id, fallback="voice")
        try:
            voice_id = normalize_voice_id(voice_id)
            app_state.engine.voice_registry.save_voice_bytes(voice_id, wav_bytes, overwrite=True)
        except (ValueError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        item = _voice_item_from_registry(app_state, voice_id)
        item.language = language or "auto"
        item.tags = ["uploaded", "custom"]
        return item

    @app.get("/api/v2/voices/{voice_id}/sample")
    async def get_voice_sample(voice_id: str) -> FileResponse:
        try:
            wavs = app_state.engine.voice_registry.resolve_voice(voice_id, validate=False)
        except (ValueError, FileNotFoundError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(str(wavs[0]), media_type="audio/wav", filename=wavs[0].name)

    @app.delete("/api/v2/voices/{voice_id}")
    async def delete_voice(voice_id: str) -> dict[str, str]:
        try:
            deleted = app_state.engine.voice_registry.delete_voice(voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if deleted is None:
            raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} not found.")
        return {"status": "deleted", "id": voice_id}

    # ------------------------------------------------------------------ TTS
    @app.post("/api/v2/tts/synthesize", response_model=AudioTrack)
    async def synthesize_tts(params: SynthesisParams) -> AudioTrack:
        started = time.perf_counter()
        resolved_lang = detect_language(params.text, params.language)
        cfg = _build_synthesis_config(params, resolved_lang)

        track_id = f"take-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        out_path = app_state.output_dir / f"{track_id}.wav"

        def _do_synth():
            app_state.ensure_engine_loaded()
            return app_state.engine.synthesize(
                params.text,
                params.voice_id,
                cfg,
                output_path=out_path,
            )

        try:
            result = await asyncio.to_thread(_do_synth)
        except (ValueError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        final_path = await asyncio.to_thread(
            apply_postprocess,
            out_path,
            params.postprocess,
            base_dir=app_state.base_dir,
            capabilities=app_state.capabilities,
        )
        rel_audio = final_path.relative_to(app_state.output_dir).as_posix()

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        duration = (
            round(len(result.wav) / float(result.sample_rate), 2)
            if getattr(result, "wav", None) is not None and result.sample_rate > 0
            else round(get_wav_duration_seconds(final_path), 2)
        )
        peaks = compute_waveform_peaks(result.wav if final_path == out_path else final_path)
        title_raw = params.text.strip()
        title = title_raw[:52] + ("…" if len(title_raw) > 52 else "")

        track = AudioTrack(
            id=track_id,
            title=title or "Synthesized take",
            text=title_raw,
            voice_id=params.voice_id,
            voice_name=params.voice_id.replace("_", " ").title(),
            language=resolved_lang,
            duration_sec=duration,
            audio_url=f"/api/v2/audio/{rel_audio}",
            created_at=utc_now_iso(),
            elapsed_ms=elapsed_ms,
            preset=params.preset,
            postprocess=params.postprocess,
            peaks=peaks,
        )
        app_state.add_history(track)
        return track

    @app.post("/api/v2/tts/stream")
    async def stream_tts(params: SynthesisParams) -> StreamingResponse:
        resolved_lang = detect_language(params.text, params.language)
        cfg = _build_synthesis_config(params, resolved_lang)

        try:
            app_state.ensure_engine_loaded()
            # Validate speaker exists before opening streaming response
            app_state.engine.voice_registry.resolve_voice(params.voice_id, validate=False)
        except (ValueError, InvalidVoiceSampleError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _audio_gen():
            async for chunk in app_state.engine.astream_pcm16(
                params.text,
                params.voice_id,
                cfg,
                include_wav_header=True,
            ):
                yield chunk

        return StreamingResponse(_audio_gen(), media_type="audio/wav")

    # ------------------------------------------------------------------ History & Audio
    @app.get("/api/v2/tts/history", response_model=list[AudioTrack])
    @app.get("/api/v2/history", response_model=list[AudioTrack])
    async def list_history() -> list[AudioTrack]:
        return list(app_state.history)

    @app.delete("/api/v2/tts/history/{track_id}")
    @app.delete("/api/v2/history/{track_id}")
    async def delete_history_item(track_id: str) -> dict[str, str]:
        removed = app_state.delete_history(track_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Track {track_id!r} not found.")
        return {"status": "deleted", "id": track_id}

    @app.get("/api/v2/audio/{filename:path}")
    async def serve_audio(filename: str) -> FileResponse:
        try:
            target = resolve_safe_path(app_state.output_dir, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Audio file not found.")
        media = "application/zip" if target.suffix.lower() == ".zip" else "audio/wav"
        return FileResponse(str(target), media_type=media, filename=target.name)

    # ------------------------------------------------------------------ Batch & Subtitles
    @app.post("/api/v2/batch/start", response_model=BatchJob)
    @app.post("/api/v2/jobs/batch", response_model=BatchJob)
    async def start_batch_job(req: BatchStartRequest) -> BatchJob:
        job_id = f"batch-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        job = BatchJob(
            job_id=job_id,
            status="running",
            sync_subtitles=req.sync_subtitles,
            voice_id=req.voice_id,
            language=req.language,
            items=[it.model_copy(update={"status": "queued", "progress": 0}) for it in req.items],
        )
        app_state.batch_jobs[job_id] = job
        app_state.batch_cancel_events[job_id] = threading.Event()

        worker = threading.Thread(
            target=_run_batch_worker,
            args=(app_state, job_id, req),
            daemon=True,
            name=f"xtts-batch-{job_id}",
        )
        worker.start()
        return job

    @app.get("/api/v2/batch/{job_id}", response_model=BatchJob)
    @app.get("/api/v2/jobs/batch/{job_id}", response_model=BatchJob)
    async def get_batch_job(job_id: str) -> BatchJob:
        job = app_state.batch_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Batch job {job_id!r} not found.")
        return job

    @app.get("/api/v2/batch/{job_id}/events")
    @app.get("/api/v2/jobs/batch/{job_id}/events")
    async def batch_job_events(job_id: str) -> StreamingResponse:
        if job_id not in app_state.batch_jobs:
            raise HTTPException(status_code=404, detail=f"Batch job {job_id!r} not found.")

        async def _sse():
            last_payload = ""
            while True:
                job = app_state.batch_jobs[job_id]
                payload = job.model_dump_json()
                if payload != last_payload:
                    yield f"data: {payload}\n\n"
                    last_payload = payload
                if job.status in ("completed", "cancelled", "error"):
                    break
                await asyncio.sleep(0.15)

        return StreamingResponse(_sse(), media_type="text/event-stream")

    @app.get("/api/v2/batch/{job_id}/zip")
    @app.get("/api/v2/jobs/batch/{job_id}/zip")
    async def download_batch_zip(job_id: str) -> FileResponse:
        zip_path = app_state.batch_dir / job_id / f"batch_{job_id}.zip"
        if not zip_path.is_file():
            raise HTTPException(status_code=404, detail="Batch ZIP archive not ready.")
        return FileResponse(str(zip_path), media_type="application/zip", filename=zip_path.name)

    @app.post("/api/v2/batch/{job_id}/cancel")
    @app.post("/api/v2/jobs/batch/{job_id}/cancel")
    async def cancel_batch_job(job_id: str) -> dict[str, str]:
        event = app_state.batch_cancel_events.get(job_id)
        if event is None:
            raise HTTPException(status_code=404, detail=f"Batch job {job_id!r} not found.")
        event.set()
        return {"status": "cancelling", "job_id": job_id}

    # ------------------------------------------------------------------ Models Manager
    @app.get("/api/v2/models", response_model=list[ModelItem])
    async def list_models() -> list[ModelItem]:
        return _list_model_items(app_state)

    @app.post("/api/v2/models/{model_id}/activate")
    async def activate_model(model_id: str) -> dict[str, Any]:
        try:
            normalized = normalize_model_version(model_id)
            await asyncio.to_thread(app_state.engine.switch_model, normalized)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "status": "ok",
            "active_model": app_state.engine.current_model or normalized,
        }

    @app.post("/api/v2/models/import", response_model=ModelItem)
    async def import_model_zip(file: UploadFile = File(...)) -> ModelItem:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded archive is empty.")

        clean_name = _slugify_name(Path(file.filename or "custom-model.zip").stem, fallback="model")
        target_dir = app_state.engine.model_store.get_model_dir(clean_name)
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise HTTPException(status_code=400, detail="Unsafe path inside model ZIP.")
                    dest = resolve_safe_path(target_dir, member_path.name)
                    dest.write_bytes(zf.read(member))
        except zipfile.BadZipFile as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Invalid ZIP archive.") from exc

        return ModelItem(
            id=clean_name,
            name=f"{clean_name} (Imported)",
            version="ft-zip",
            kind="finetuned",
            size_gb=dir_size_gb(target_dir),
            languages=DEFAULT_MODEL_LANGUAGES,
            active=False,
            created_at=utc_now_iso(),
            description=f"Imported XTTS checkpoint from {file.filename}",
        )

    @app.delete("/api/v2/models/{model_id}")
    async def delete_model(model_id: str) -> dict[str, str]:
        try:
            normalized = normalize_model_version(model_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active = app_state.engine.current_model or app_state.engine.config.model_version
        if normalized == active:
            raise HTTPException(status_code=400, detail="Cannot delete the currently active model.")

        model_dir = app_state.engine.model_store.get_model_dir(normalized)
        if not model_dir.is_dir():
            if normalized in OFFICIAL_MODEL_VERSIONS:
                return {"status": "deleted", "id": normalized}
            raise HTTPException(status_code=404, detail=f"Model {normalized!r} not found.")

        shutil.rmtree(model_dir)
        return {"status": "deleted", "id": normalized}

    # ------------------------------------------------------------------ Optional Tools / Plugins
    @app.get("/api/v2/tools/rvc/models")
    async def list_rvc_models() -> list[dict[str, str]]:
        from scripts import voice2voice

        return voice2voice.get_rvc_models(app_state.base_dir)

    @app.get("/api/v2/tools/openvoice/refs")
    async def list_openvoice_refs() -> list[str]:
        from scripts import voice2voice

        return voice2voice.get_openvoice_refs(app_state.base_dir)

    @app.post("/api/v2/tools/{tool}", response_model=ToolJobResult)
    async def run_tool_endpoint(tool: ToolName, payload: dict[str, Any]) -> ToolJobResult:
        cap_map = {
            "rvc": app_state.capabilities.rvc,
            "openvoice": app_state.capabilities.openvoice,
            "resemble": app_state.capabilities.resemble,
            "translate": app_state.capabilities.translate,
        }
        if not cap_map[tool]:
            raise HTTPException(
                status_code=501,
                detail=(
                    f"Plugin '{tool}' is not enabled. Install optional dependencies "
                    f"(pip install -r requirements-plugins.txt) or start with --{tool if tool != 'openvoice' else 'rvc'}."
                ),
            )

        source_path = _resolve_tool_source_file(app_state, payload.get("source_file"))
        job_id = f"{tool}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        out_path = app_state.tools_dir / f"{job_id}.wav"

        transcript: str | None = None
        translated_text: str | None = None
        title = tool

        try:
            if tool == "rvc":
                model_name = str(payload.get("model") or "")
                await asyncio.to_thread(
                    run_rvc_conversion,
                    base_dir=app_state.base_dir,
                    input_path=source_path,
                    output_path=out_path,
                    model_name=model_name,
                    pitch=int(payload.get("pitch", 0)),
                    index_rate=float(payload.get("index_rate", 0.75)),
                    f0_method=str(payload.get("f0_method", "rmvpe")),
                )
                title = f"RVC · {model_name}"
            elif tool == "openvoice":
                ref_voice = str(payload.get("ref_voice") or "")
                await asyncio.to_thread(
                    run_openvoice_conversion,
                    base_dir=app_state.base_dir,
                    input_path=source_path,
                    output_path=out_path,
                    ref_voice=ref_voice,
                )
                title = f"OpenVoice · {ref_voice}"
            elif tool == "resemble":
                denoise_only = bool(payload.get("denoise_only", False))
                await asyncio.to_thread(
                    run_resemble_enhance,
                    source_path,
                    out_path,
                    denoise_only=denoise_only,
                    nfe_steps=int(payload.get("nfe_steps", 64)),
                    tau=float(payload.get("tau", 0.5)),
                )
                title = "Resemble · Denoise" if denoise_only else "Resemble · Studio Enhance"
            elif tool == "translate":
                src_lang = str(payload.get("source_lang", "en"))
                tgt_lang = str(payload.get("target_lang", "ru"))
                app_state.ensure_engine_loaded()
                _, transcript, translated_text = await asyncio.to_thread(
                    run_audio_translate,
                    engine=app_state.engine,
                    input_path=source_path,
                    output_path=out_path,
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    whisper_model=str(payload.get("whisper_model", "base")),
                )
                title = f"Translate · {src_lang} → {tgt_lang}"
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rel_audio = out_path.relative_to(app_state.output_dir).as_posix()
        duration = round(get_wav_duration_seconds(out_path), 2) if out_path.is_file() else 0.0
        return ToolJobResult(
            id=job_id,
            tool=tool,
            title=title,
            audio_url=f"/api/v2/audio/{rel_audio}",
            duration_sec=duration,
            transcript=transcript,
            translated_text=translated_text,
            peaks=compute_waveform_peaks(out_path),
        )

    # ------------------------------------------------------------------ Embedded SPA (no Node.js)
    if resolved_static.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="spa")
    else:
        logger.warning(f"Static SPA directory not found at {resolved_static}; API-only mode active.")

    return app
