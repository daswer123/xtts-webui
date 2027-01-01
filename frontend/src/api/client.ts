import type {
  AudioTrack,
  BatchFileItem,
  BatchJob,
  DatasetPrepState,
  ExportResult,
  HealthResponse,
  LossPoint,
  ModelItem,
  PresetName,
  SynthesisParams,
  ToolJobResult,
  TrainConfig,
  TrainState,
  VoiceItem,
} from '../types/api';
import { createDemoWavUrl, generateDeterministicPeaks } from './mockAudio';
import {
  DEMO_DATASET_SEGMENTS,
  DEMO_LOSS_HISTORY,
  INITIAL_HEALTH,
  INITIAL_HISTORY,
  INITIAL_MODELS,
  INITIAL_VOICES,
} from './mockData';

const URL_MOCK =
  typeof window !== 'undefined' &&
  (new URLSearchParams(window.location.search).get('demo') === '1' ||
    new URLSearchParams(window.location.search).get('mock') === '1');
const FORCE_MOCK = import.meta.env.VITE_MOCK_API === '1' || URL_MOCK;
const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? '';

class XttsStudioClient {
  private mockMode: boolean = FORCE_MOCK;
  private voices: VoiceItem[] = [...INITIAL_VOICES];
  private models: ModelItem[] = [...INITIAL_MODELS];
  private history: AudioTrack[] = [...INITIAL_HISTORY];
  private healthState: HealthResponse = { ...INITIAL_HEALTH };

  isMockMode(): boolean {
    return this.mockMode;
  }

  private async requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 4500);
    try {
      const res = await fetch(`${API_BASE}${path}`, {
        ...init,
        signal: init?.signal ?? controller.signal,
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${res.statusText}`);
      }
      return (await res.json()) as T;
    } finally {
      clearTimeout(timeout);
    }
  }

  async getHealth(): Promise<{ health: HealthResponse; isMock: boolean }> {
    if (FORCE_MOCK) {
      this.mockMode = true;
      return { health: this.healthState, isMock: true };
    }
    try {
      const health = await this.requestJson<HealthResponse>('/api/v2/health');
      this.mockMode = false;
      this.healthState = health;
      return { health, isMock: false };
    } catch {
      this.mockMode = true;
      return { health: this.healthState, isMock: true };
    }
  }

  async listVoices(): Promise<VoiceItem[]> {
    if (this.mockMode) return [...this.voices];
    try {
      return await this.requestJson<VoiceItem[]>('/api/v2/voices');
    } catch {
      return [...this.voices];
    }
  }

  async uploadVoice(file: File, name?: string, language = 'auto'): Promise<VoiceItem> {
    if (!this.mockMode) {
      const fd = new FormData();
      fd.append('file', file);
      if (name) fd.append('name', name);
      fd.append('language', language);
      return await this.requestJson<VoiceItem>('/api/v2/voices', { method: 'POST', body: fd });
    }
    await sleep(320);
    const cleanName = (name || file.name.replace(/\.[^.]+$/, '')).slice(0, 42);
    const url = URL.createObjectURL(file);
    const item: VoiceItem = {
      id: `custom-${Date.now()}`,
      name: cleanName,
      kind: 'custom',
      language: language === 'auto' ? 'en' : language,
      duration_sec: 6.5,
      sample_url: url,
      tags: ['uploaded', 'custom'],
      created_at: new Date().toISOString(),
    };
    this.voices = [item, ...this.voices];
    return item;
  }

  async deleteVoice(voiceId: string): Promise<void> {
    if (!this.mockMode) {
      await fetch(`${API_BASE}/api/v2/voices/${encodeURIComponent(voiceId)}`, { method: 'DELETE' });
      return;
    }
    this.voices = this.voices.filter((v) => v.id !== voiceId);
  }

  async listHistory(): Promise<AudioTrack[]> {
    if (this.mockMode) return [...this.history];
    try {
      return await this.requestJson<AudioTrack[]>('/api/v2/tts/history');
    } catch {
      return [...this.history];
    }
  }

  async synthesize(
    params: SynthesisParams,
    preset: PresetName,
    stream: boolean,
  ): Promise<AudioTrack> {
    if (!this.mockMode) {
      const endpoint = stream ? '/api/v2/tts/stream' : '/api/v2/tts/synthesize';
      if (stream) {
        const res = await fetch(`${API_BASE}${endpoint}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(params),
        });
        if (!res.ok) throw new Error(`Stream synthesis failed: ${res.status}`);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const voice = this.voices.find((v) => v.id === params.voice_id);
        return {
          id: `take-${Date.now()}`,
          title: params.text.trim().slice(0, 48) || 'Synthesized take',
          text: params.text,
          voice_id: params.voice_id,
          voice_name: voice?.name ?? params.voice_id,
          language: params.language,
          duration_sec: Math.max(1.5, params.text.length / 16),
          audio_url: url,
          created_at: new Date().toISOString(),
          elapsed_ms: 620,
          preset,
          postprocess: { ...params.postprocess },
          peaks: generateDeterministicPeaks(params.text + Date.now()),
        };
      }
      return await this.requestJson<AudioTrack>(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      });
    }

    const start = performance.now();
    await sleep(stream ? 420 : 680);
    const voice = this.voices.find((v) => v.id === params.voice_id) ?? this.voices[0];
    const detectedLang =
      params.language === 'auto'
        ? /[а-яА-ЯёЁ]/.test(params.text)
          ? 'ru'
          : 'en'
        : params.language;
    const estDuration = Math.max(2.2, Math.min(18, (params.text.trim().length / 17) / params.speed));
    const id = `take-${Date.now()}`;
    const track: AudioTrack = {
      id,
      title: params.text.trim().slice(0, 52) + (params.text.trim().length > 52 ? '…' : ''),
      text: params.text.trim(),
      voice_id: voice.id,
      voice_name: voice.name,
      language: detectedLang,
      duration_sec: Number(estDuration.toFixed(1)),
      audio_url: createDemoWavUrl(id, Math.min(6, estDuration)),
      created_at: new Date().toISOString(),
      elapsed_ms: Math.round(performance.now() - start),
      preset,
      postprocess: { ...params.postprocess },
      peaks: generateDeterministicPeaks(id + params.text),
    };
    this.history = [track, ...this.history];
    return track;
  }

  /**
   * Starts a Batch / Subtitles job and streams item progress via SSE (or simulated SSE in Mock mode).
   */
  startBatch(
    items: BatchFileItem[],
    options: { voice_id: string; language: string; sync_subtitles: boolean },
    onUpdate: (job: BatchJob) => void,
  ): () => void {
    const jobId = `batch-${Date.now()}`;
    if (!this.mockMode) {
      let es: EventSource | null = null;
      let closed = false;
      fetch(`${API_BASE}/api/v2/batch/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items, ...options }),
      })
        .then((r) => r.json())
        .then((data: { job_id: string }) => {
          if (closed) return;
          es = new EventSource(`${API_BASE}/api/v2/batch/${encodeURIComponent(data.job_id)}/events`);
          es.onmessage = (ev) => {
            try {
              onUpdate(JSON.parse(ev.data) as BatchJob);
            } catch {
              // ignore malformed chunk
            }
          };
          es.onerror = () => es?.close();
        })
        .catch(() => {
          onUpdate({
            job_id: jobId,
            status: 'error',
            sync_subtitles: options.sync_subtitles,
            voice_id: options.voice_id,
            language: options.language,
            items,
          });
        });

      return () => {
        closed = true;
        es?.close();
      };
    }

    let cancelled = false;
    const stateItems: BatchFileItem[] = items.map((it) =>
      it.status === 'done'
        ? it
        : { ...it, status: 'queued', progress: 0, error: undefined },
    );

    const emit = (status: BatchJob['status'], zipUrl?: string) => {
      onUpdate({
        job_id: jobId,
        status,
        sync_subtitles: options.sync_subtitles,
        voice_id: options.voice_id,
        language: options.language,
        items: stateItems.map((x) => ({ ...x })),
        zip_url: zipUrl,
      });
    };

    (async () => {
      emit('running');
      for (let idx = 0; idx < stateItems.length; idx++) {
        if (cancelled) {
          for (let j = idx; j < stateItems.length; j++) {
            if (stateItems[j].status !== 'done') {
              stateItems[j].status = 'cancelled';
            }
          }
          emit('cancelled');
          return;
        }
        if (stateItems[idx].status === 'done') continue;
        stateItems[idx].status = 'processing';
        for (let p = 15; p <= 100; p += 20) {
          if (cancelled) break;
          stateItems[idx].progress = Math.min(100, p);
          emit('running');
          await sleep(160);
        }
        if (cancelled) {
          stateItems[idx].status = 'cancelled';
          emit('cancelled');
          return;
        }
        stateItems[idx].progress = 100;
        stateItems[idx].status = 'done';
        stateItems[idx].duration_sec = Number((stateItems[idx].segments * 2.4).toFixed(1));
        stateItems[idx].output_url = createDemoWavUrl(stateItems[idx].id, 3.6);
        emit('running');
      }

      const zipBlob = new Blob(
        [
          `XTTS Studio Batch Export (${jobId})\nFiles: ${stateItems
            .map((i) => i.filename)
            .join(', ')}\nSync subtitles: ${options.sync_subtitles}\n`,
        ],
        { type: 'application/zip' },
      );
      emit('completed', URL.createObjectURL(zipBlob));
    })();

    return () => {
      cancelled = true;
    };
  }

  async runTool(
    tool: 'rvc' | 'openvoice' | 'resemble' | 'translate',
    payload: Record<string, unknown>,
  ): Promise<ToolJobResult> {
    if (!this.mockMode) {
      return await this.requestJson<ToolJobResult>(`/api/v2/tools/${tool}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
    }
    await sleep(650);
    const id = `${tool}-${Date.now()}`;
    const labelMap: Record<typeof tool, string> = {
      rvc: `RVC · ${String(payload.model ?? 'studio_baritone_v2.pth')}`,
      openvoice: `OpenVoice · ${String(payload.ref_voice ?? 'Claribel Dervla')}`,
      resemble: payload.denoise_only ? 'Resemble · Denoise' : 'Resemble · Studio Enhance',
      translate: `Translate · ${String(payload.source_lang ?? 'en')} → ${String(payload.target_lang ?? 'ru')}`,
    };
    return {
      id,
      tool,
      title: labelMap[tool],
      audio_url: createDemoWavUrl(id, 4.0),
      duration_sec: 4.0,
      transcript:
        tool === 'translate'
          ? 'Neural voice cloning now runs locally with low latency and studio clarity.'
          : undefined,
      translated_text:
        tool === 'translate'
          ? 'Нейронное клонирование голоса теперь работает локально с низкой задержкой и студийной чистотой.'
          : undefined,
      peaks: generateDeterministicPeaks(id),
    };
  }

  async listModels(): Promise<ModelItem[]> {
    if (this.mockMode) return [...this.models];
    try {
      return await this.requestJson<ModelItem[]>('/api/v2/models');
    } catch {
      return [...this.models];
    }
  }

  async activateModel(modelId: string): Promise<ModelItem[]> {
    if (!this.mockMode) {
      await this.requestJson(`/api/v2/models/${encodeURIComponent(modelId)}/activate`, {
        method: 'POST',
      });
      return this.listModels();
    }
    await sleep(420);
    this.models = this.models.map((m) => ({ ...m, active: m.id === modelId }));
    this.healthState = { ...this.healthState, active_model: modelId };
    return [...this.models];
  }

  async importModelZip(file: File): Promise<ModelItem> {
    if (!this.mockMode) {
      const fd = new FormData();
      fd.append('file', file);
      return await this.requestJson<ModelItem>('/api/v2/models/import', {
        method: 'POST',
        body: fd,
      });
    }
    await sleep(540);
    const cleanName = file.name.replace(/\.zip$/i, '') || 'custom-finetune';
    const created: ModelItem = {
      id: `ft-${Date.now()}`,
      name: `${cleanName} (Imported)`,
      version: 'ft-zip',
      kind: 'finetuned',
      size_gb: Number(Math.max(0.4, file.size / (1024 * 1024 * 1024) || 1.68).toFixed(2)),
      languages: ['en', 'ru'],
      active: false,
      created_at: new Date().toISOString(),
      description: `Imported fine-tuned XTTS checkpoint from ${file.name}.`,
    };
    this.models = [created, ...this.models];
    return created;
  }

  async deleteModel(modelId: string): Promise<void> {
    if (!this.mockMode) {
      await fetch(`${API_BASE}/api/v2/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' });
      return;
    }
    this.models = this.models.filter((m) => m.id !== modelId);
  }

  startDatasetPrep(
    options: { files: string[]; language: string; whisper_model: string },
    onUpdate: (state: DatasetPrepState) => void,
  ): () => void {
    let cancelled = false;
    if (!this.mockMode) {
      let es: EventSource | null = null;
      fetch(`${API_BASE}/api/v2/finetune/dataset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(options),
      })
        .then((r) => r.json())
        .then((data: { job_id: string }) => {
          if (cancelled) return;
          es = new EventSource(
            `${API_BASE}/api/v2/finetune/dataset/${encodeURIComponent(data.job_id)}/events`,
          );
          es.onmessage = (ev) => onUpdate(JSON.parse(ev.data) as DatasetPrepState);
          es.onerror = () => es?.close();
        })
        .catch(() => {
          // fallback handled in UI
        });
      return () => {
        cancelled = true;
        es?.close();
      };
    }

    (async () => {
      const stages = [
        { p: 18, stage: 'Normalizing sample rate to 22.05 kHz mono...' },
        { p: 42, stage: `Running VAD & Whisper (${options.whisper_model}) alignment...` },
        { p: 76, stage: 'Filtering silence & writing metadata_train.csv / eval...' },
        { p: 100, stage: 'Dataset ready for training' },
      ];
      for (const s of stages) {
        if (cancelled) return;
        onUpdate({
          job_id: 'ds-demo',
          status: s.p === 100 ? 'ready' : 'running',
          progress: s.p,
          stage: s.stage,
          language: options.language,
          whisper_model: options.whisper_model,
          total_duration_sec: s.p === 100 ? 22.2 : 0,
          segments: s.p === 100 ? DEMO_DATASET_SEGMENTS : [],
          dataset_zip_url:
            s.p === 100
              ? URL.createObjectURL(
                  new Blob(['XTTS Studio dataset.zip metadata'], { type: 'application/zip' }),
                )
              : undefined,
        });
        await sleep(380);
      }
    })();

    return () => {
      cancelled = true;
    };
  }

  startTraining(config: TrainConfig, onUpdate: (state: TrainState) => void): () => void {
    let cancelled = false;
    if (!this.mockMode) {
      let es: EventSource | null = null;
      fetch(`${API_BASE}/api/v2/finetune/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      })
        .then((r) => r.json())
        .then((data: { job_id: string }) => {
          if (cancelled) return;
          es = new EventSource(
            `${API_BASE}/api/v2/finetune/train/${encodeURIComponent(data.job_id)}/events`,
          );
          es.onmessage = (ev) => onUpdate(JSON.parse(ev.data) as TrainState);
          es.onerror = () => es?.close();
        })
        .catch(() => {});
      return () => {
        cancelled = true;
        es?.close();
      };
    }

    (async () => {
      const history: LossPoint[] = [];
      const logs: string[] = [
        `[init] Profile=${config.vram_profile.toUpperCase()} batch=${config.batch_size} grad_accum=${config.grad_accum} lr=${config.learning_rate}`,
        `[init] Loaded base checkpoint ${config.base_model} (fp16 amp enabled)`,
      ];
      const total = config.epochs;
      for (let ep = 1; ep <= total; ep++) {
        if (cancelled) {
          onUpdate({
            job_id: 'ft-demo',
            status: 'stopped',
            current_epoch: ep - 1,
            total_epochs: total,
            progress: Math.round(((ep - 1) / total) * 100),
            eta_sec: 0,
            loss_history: [...history],
            logs: [...logs, '[stop] Training stopped by operator. Latest checkpoint preserved.'],
            checkpoint_path: 'run/training/GPT_XTTS_FT/best_model.pth',
          });
          return;
        }
        const decay = Math.exp(-ep * 0.24);
        const trainLoss = Number((0.78 + 2.25 * decay + (ep % 2) * 0.03).toFixed(3));
        const evalLoss = Number((0.92 + 2.18 * decay + 0.05).toFixed(3));
        history.push({ step: ep * 50, epoch: ep, train_loss: trainLoss, eval_loss: evalLoss });
        logs.push(
          `[epoch ${ep}/${total}] step=${ep * 50} train_loss=${trainLoss.toFixed(3)} eval_loss=${evalLoss.toFixed(3)} vram=11.4GB`,
        );
        const done = ep === total;
        onUpdate({
          job_id: 'ft-demo',
          status: done ? 'completed' : 'running',
          current_epoch: ep,
          total_epochs: total,
          progress: Math.round((ep / total) * 100),
          eta_sec: (total - ep) * 18,
          loss_history: [...history],
          logs: [...logs],
          checkpoint_path: 'run/training/GPT_XTTS_FT/best_model.pth',
        });
        await sleep(360);
      }
    })();

    return () => {
      cancelled = true;
    };
  }

  async optimizeCheckpoint(): Promise<{ size_gb: number; log: string }> {
    if (!this.mockMode) {
      return await this.requestJson('/api/v2/finetune/optimize', { method: 'POST' });
    }
    await sleep(520);
    return {
      size_gb: 1.71,
      log: '[optimize] Stripped optimizer states & pruned unused tensors: 5.14 GB → 1.71 GB',
    };
  }

  async exportFinetunedModel(
    modelName: string,
    target: 'zip' | 'models',
  ): Promise<ExportResult> {
    if (!this.mockMode) {
      return await this.requestJson<ExportResult>('/api/v2/finetune/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_name: modelName, target }),
      });
    }
    await sleep(450);
    if (target === 'models') {
      const id = `ft-${Date.now()}`;
      const newModel: ModelItem = {
        id,
        name: `${modelName} (Fine-tuned)`,
        version: 'ft-v2',
        kind: 'finetuned',
        size_gb: 1.71,
        languages: ['en', 'ru'],
        active: false,
        created_at: new Date().toISOString(),
        description: 'Exported directly from XTTS Finetune Wizard.',
      };
      this.models = [newModel, ...this.models];
      return {
        target,
        model_name: modelName,
        model_id: id,
        message: `Installed "${modelName}" to models/ directory and registered in Models Manager.`,
      };
    }
    const zipBlob = new Blob([`XTTS Fine-tuned Model Archive: ${modelName}\n`], {
      type: 'application/zip',
    });
    return {
      target,
      model_name: modelName,
      download_url: URL.createObjectURL(zipBlob),
      message: `Archive ${modelName}.zip ready for download.`,
    };
  }

  getInitialLossHistory(): LossPoint[] {
    return [...DEMO_LOSS_HISTORY];
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export const apiClient = new XttsStudioClient();
