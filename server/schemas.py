"""Pydantic v2 API schemas matching xtts-studio-ui TypeScript contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AppMode = Literal["webui", "finetune"]
PresetName = Literal["natural", "expressive", "stable", "custom"]
BatchItemStatus = Literal["queued", "processing", "done", "error", "cancelled"]
BatchJobStatus = Literal["idle", "running", "completed", "cancelled", "error"]
ToolName = Literal["rvc", "openvoice", "resemble", "translate"]


class Capabilities(BaseModel):
    tts: bool = True
    streaming: bool = True
    batch: bool = True
    subtitles: bool = True
    rvc: bool = False
    openvoice: bool = False
    resemble: bool = False
    translate: bool = False
    finetune: bool = False


class GpuInfo(BaseModel):
    available: bool = False
    name: str = "CPU"
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    cuda_version: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str = "2.0.0"
    mode: AppMode = "webui"
    active_model: str = "v2.0.2"
    gpu: GpuInfo
    capabilities: Capabilities


class VoiceItem(BaseModel):
    id: str
    name: str
    kind: Literal["builtin", "custom"] = "custom"
    language: str = "auto"
    duration_sec: float = 0.0
    sample_url: str
    tags: list[str] = Field(default_factory=list)
    created_at: str


class PostProcessConfig(BaseModel):
    denoise: bool = False
    resemble: bool = False
    rvc: bool = False
    rvc_model: str | None = None
    rvc_pitch: int = 0


class SynthesisParams(BaseModel):
    text: str = Field(..., min_length=1)
    voice_id: str = Field(..., min_length=1)
    language: str = "auto"
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    temperature: float = Field(default=0.75, gt=0.0, le=2.0)
    top_k: int = Field(default=50, ge=1, le=200)
    top_p: float = Field(default=0.85, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=5.0, ge=1.0, le=20.0)
    length_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    enable_text_splitting: bool = True
    preset: PresetName = "natural"
    postprocess: PostProcessConfig = Field(default_factory=PostProcessConfig)


class AudioTrack(BaseModel):
    id: str
    title: str
    text: str
    voice_id: str
    voice_name: str
    language: str
    duration_sec: float
    audio_url: str
    created_at: str
    elapsed_ms: int
    preset: PresetName = "natural"
    postprocess: PostProcessConfig = Field(default_factory=PostProcessConfig)
    peaks: list[float] = Field(default_factory=list)


class BatchFileItem(BaseModel):
    id: str
    filename: str
    format: Literal["txt", "srt", "ass"] = "txt"
    segments: int = 1
    progress: int = Field(default=0, ge=0, le=100)
    status: BatchItemStatus = "queued"
    output_url: str | None = None
    error: str | None = None
    duration_sec: float | None = None
    content: str | None = None


class BatchStartRequest(BaseModel):
    items: list[BatchFileItem] = Field(..., min_length=1)
    voice_id: str = Field(..., min_length=1)
    language: str = "auto"
    sync_subtitles: bool = False
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    temperature: float = Field(default=0.75, gt=0.0, le=2.0)


class BatchJob(BaseModel):
    job_id: str
    status: BatchJobStatus = "idle"
    sync_subtitles: bool = False
    voice_id: str
    language: str = "auto"
    items: list[BatchFileItem] = Field(default_factory=list)
    zip_url: str | None = None


class ToolJobResult(BaseModel):
    id: str
    tool: ToolName
    title: str
    audio_url: str
    duration_sec: float
    transcript: str | None = None
    translated_text: str | None = None
    peaks: list[float] = Field(default_factory=list)


class ModelItem(BaseModel):
    id: str
    name: str
    version: str
    kind: Literal["base", "finetuned"] = "base"
    size_gb: float = 0.0
    languages: list[str] = Field(default_factory=list)
    active: bool = False
    created_at: str
    description: str = ""
