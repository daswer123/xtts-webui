export type AppMode = 'webui' | 'finetune';

export type NavTab = 'studio' | 'batch' | 'tools' | 'models' | 'finetune';

export type Locale = 'en' | 'ru';

export type PresetName = 'natural' | 'expressive' | 'stable' | 'custom';

export interface Capabilities {
  tts: boolean;
  streaming: boolean;
  batch: boolean;
  subtitles: boolean;
  rvc: boolean;
  openvoice: boolean;
  resemble: boolean;
  translate: boolean;
  finetune: boolean;
}

export interface GpuInfo {
  available: boolean;
  name: string;
  vram_used_gb: number;
  vram_total_gb: number;
  cuda_version?: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  mode: AppMode;
  active_model: string;
  gpu: GpuInfo;
  capabilities: Capabilities;
}

export interface VoiceItem {
  id: string;
  name: string;
  kind: 'builtin' | 'custom';
  language: string;
  duration_sec: number;
  sample_url: string;
  tags: string[];
  created_at: string;
}

export interface PostProcessConfig {
  denoise: boolean;
  resemble: boolean;
  rvc: boolean;
  rvc_model?: string;
  rvc_pitch?: number;
}

export interface SynthesisParams {
  text: string;
  voice_id: string;
  language: string; // 'auto' or ISO code
  speed: number;
  temperature: number;
  top_k: number;
  top_p: number;
  repetition_penalty: number;
  length_penalty: number;
  enable_text_splitting: boolean;
  postprocess: PostProcessConfig;
}

export interface AudioTrack {
  id: string;
  title: string;
  text: string;
  voice_id: string;
  voice_name: string;
  language: string;
  duration_sec: number;
  audio_url: string;
  created_at: string;
  elapsed_ms: number;
  preset: PresetName;
  postprocess: PostProcessConfig;
  peaks: number[];
}

export type BatchItemStatus = 'queued' | 'processing' | 'done' | 'error' | 'cancelled';

export interface BatchFileItem {
  id: string;
  filename: string;
  format: 'txt' | 'srt' | 'ass';
  segments: number;
  progress: number; // 0..100
  status: BatchItemStatus;
  output_url?: string;
  error?: string;
  duration_sec?: number;
}

export interface BatchJob {
  job_id: string;
  status: 'idle' | 'running' | 'completed' | 'cancelled' | 'error';
  sync_subtitles: boolean;
  voice_id: string;
  language: string;
  items: BatchFileItem[];
  zip_url?: string;
}

export interface ToolJobResult {
  id: string;
  tool: 'rvc' | 'openvoice' | 'resemble' | 'translate';
  title: string;
  audio_url: string;
  duration_sec: number;
  transcript?: string;
  translated_text?: string;
  peaks: number[];
}

export interface ModelItem {
  id: string;
  name: string;
  version: string;
  kind: 'base' | 'finetuned';
  size_gb: number;
  languages: string[];
  active: boolean;
  created_at: string;
  description: string;
}

export interface DatasetSegment {
  id: string;
  index: number;
  text: string;
  duration_sec: number;
  audio_url: string;
  speaker: string;
}

export interface DatasetPrepState {
  job_id?: string;
  status: 'idle' | 'running' | 'ready' | 'error';
  progress: number;
  stage: string;
  language: string;
  whisper_model: string;
  total_duration_sec: number;
  segments: DatasetSegment[];
  dataset_zip_url?: string;
}

export type VramProfileId = '8gb' | '12gb' | '24gb';

export interface TrainConfig {
  vram_profile: VramProfileId;
  epochs: number;
  batch_size: number;
  grad_accum: number;
  learning_rate: number;
  max_audio_sec: number;
  language: string;
  base_model: string;
}

export interface LossPoint {
  step: number;
  epoch: number;
  train_loss: number;
  eval_loss: number;
}

export interface TrainState {
  job_id?: string;
  status: 'idle' | 'running' | 'completed' | 'stopped' | 'optimizing' | 'optimized' | 'error';
  current_epoch: number;
  total_epochs: number;
  progress: number;
  eta_sec: number;
  loss_history: LossPoint[];
  logs: string[];
  checkpoint_path?: string;
  optimized_size_gb?: number;
}

export interface ExportResult {
  target: 'zip' | 'models';
  model_name: string;
  download_url?: string;
  model_id?: string;
  message: string;
}
