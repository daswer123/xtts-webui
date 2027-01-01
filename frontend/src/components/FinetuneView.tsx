import React, { useRef, useState } from 'react';
import {
  Archive,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  FileAudio,
  FolderCheck,
  Loader2,
  Play,
  Sparkles,
  Square,
  Terminal,
  Upload,
  Zap,
} from 'lucide-react';
import type {
  AudioTrack,
  DatasetPrepState,
  ExportResult,
  GpuInfo,
  LossPoint,
  TrainConfig,
  TrainState,
  VramProfileId,
} from '../types/api';
import { DEMO_DATASET_SEGMENTS, LANGUAGES } from '../api/mockData';
import { createDemoWavUrl, generateDeterministicPeaks } from '../api/mockAudio';
import { apiClient } from '../api/client';
import { useI18n } from '../i18n/useI18n';

interface FinetuneViewProps {
  gpu: GpuInfo;
  onPlayTrack: (track: AudioTrack) => void;
  onModelExported: () => Promise<void>;
}

const VRAM_PRESETS: Record<VramProfileId, { batch_size: number; grad_accum: number; max_audio_sec: number }> = {
  '8gb': { batch_size: 2, grad_accum: 126, max_audio_sec: 11 },
  '12gb': { batch_size: 4, grad_accum: 64, max_audio_sec: 14 },
  '24gb': { batch_size: 8, grad_accum: 32, max_audio_sec: 18 },
};

export const FinetuneView: React.FC<FinetuneViewProps> = ({
  gpu,
  onPlayTrack,
  onModelExported,
}) => {
  const { t } = useI18n();
  const [step, setStep] = useState<1 | 2 | 3>(2);

  // Step 1: Dataset Prep
  const [uploadedAudio, setUploadedAudio] = useState<string[]>([
    'studio_session_part1.wav',
    'studio_session_part2.wav',
  ]);
  const [datasetLang, setDatasetLang] = useState('en');
  const [whisperModel, setWhisperModel] = useState('large-v3');
  const [datasetState, setDatasetState] = useState<DatasetPrepState>({
    status: 'ready',
    progress: 100,
    stage: 'Dataset ready for training',
    language: 'en',
    whisper_model: 'large-v3',
    total_duration_sec: 22.2,
    segments: DEMO_DATASET_SEGMENTS,
    dataset_zip_url: URL.createObjectURL(new Blob(['demo dataset.zip'], { type: 'application/zip' })),
  });
  const datasetCancelRef = useRef<(() => void) | null>(null);
  const rawAudioInputRef = useRef<HTMLInputElement | null>(null);

  // Step 2: Train & Optimize
  const [trainConfig, setTrainConfig] = useState<TrainConfig>({
    vram_profile: '12gb',
    epochs: 10,
    batch_size: 4,
    grad_accum: 64,
    learning_rate: 5e-6,
    max_audio_sec: 14,
    language: 'en',
    base_model: 'xtts-v2.0.3-base',
  });
  const [trainState, setTrainState] = useState<TrainState>({
    status: 'completed',
    current_epoch: 6,
    total_epochs: 6,
    progress: 100,
    eta_sec: 0,
    loss_history: apiClient.getInitialLossHistory(),
    logs: [
      '[init] Profile=12GB batch=4 grad_accum=64 lr=5e-6',
      '[init] Loaded base checkpoint xtts-v2.0.3-base (fp16 amp enabled)',
      '[epoch 1/6] step=50 train_loss=2.840 eval_loss=2.910 vram=11.2GB',
      '[epoch 3/6] step=150 train_loss=1.920 eval_loss=2.080 vram=11.4GB',
      '[epoch 6/6] step=300 train_loss=1.250 eval_loss=1.520 vram=11.4GB',
      '[done] Best checkpoint saved → run/training/GPT_XTTS_FT/best_model.pth',
    ],
    checkpoint_path: 'run/training/GPT_XTTS_FT/best_model.pth',
  });
  const trainCancelRef = useRef<(() => void) | null>(null);

  // Step 3: Test & Export
  const [testText, setTestText] = useState(
    'This is a live audition take from my newly fine-tuned XTTS v2 voice checkpoint.',
  );
  const [testing, setTesting] = useState(false);
  const [exportModelName, setExportModelName] = useState('my-studio-voice-v1');
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);

  const handleVramProfile = (profile: VramProfileId) => {
    const p = VRAM_PRESETS[profile];
    setTrainConfig((prev) => ({
      ...prev,
      vram_profile: profile,
      batch_size: p.batch_size,
      grad_accum: p.grad_accum,
      max_audio_sec: p.max_audio_sec,
    }));
  };

  const startDatasetPrep = () => {
    datasetCancelRef.current?.();
    datasetCancelRef.current = apiClient.startDatasetPrep(
      { files: uploadedAudio, language: datasetLang, whisper_model: whisperModel },
      (next) => setDatasetState(next),
    );
  };

  const startTraining = () => {
    trainCancelRef.current?.();
    trainCancelRef.current = apiClient.startTraining(
      { ...trainConfig, language: datasetLang },
      (next) => setTrainState(next),
    );
  };

  const stopTraining = () => {
    trainCancelRef.current?.();
    trainCancelRef.current = null;
  };

  const handleOptimize = async () => {
    setTrainState((prev) => ({ ...prev, status: 'optimizing' }));
    const res = await apiClient.optimizeCheckpoint();
    setTrainState((prev) => ({
      ...prev,
      status: 'optimized',
      optimized_size_gb: res.size_gb,
      logs: [...prev.logs, res.log],
    }));
  };

  const handleRunTest = async () => {
    if (!testText.trim()) return;
    setTesting(true);
    try {
      await new Promise((r) => setTimeout(r, 420));
      const id = `ft-test-${Date.now()}`;
      onPlayTrack({
        id,
        title: `Finetune Audition · ${exportModelName}`,
        text: testText,
        voice_id: 'finetune-preview',
        voice_name: exportModelName,
        language: datasetLang,
        duration_sec: 4.3,
        audio_url: createDemoWavUrl(id, 4.3),
        created_at: new Date().toISOString(),
        elapsed_ms: 420,
        preset: 'natural',
        postprocess: { denoise: false, resemble: false, rvc: false },
        peaks: generateDeterministicPeaks(id),
      });
    } finally {
      setTesting(false);
    }
  };

  const handleExport = async (target: 'zip' | 'models') => {
    setExporting(true);
    try {
      const res = await apiClient.exportFinetunedModel(exportModelName.trim() || 'custom-xtts', target);
      setExportResult(res);
      if (target === 'models') {
        await onModelExported();
      }
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-3.5 sm:space-y-4 p-3 sm:p-4">
      {/* Wizard Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 sm:gap-4 rounded-xl border border-[#242936] bg-[#13161d] p-3.5 sm:p-4">
        <div className="min-w-0">
          <h1 className="text-base font-semibold text-zinc-100">{t.finetune.title}</h1>
          <p className="mt-0.5 text-xs text-zinc-400">{t.finetune.subtitle}</p>
        </div>

        {/* Stepper */}
        <div className="grid w-full grid-cols-3 gap-1 rounded-lg border border-[#242936] bg-[#0e1117] p-1 sm:flex sm:w-auto sm:items-center sm:gap-1.5">
          {(
            [
              [1, t.finetune.step1],
              [2, t.finetune.step2],
              [3, t.finetune.step3],
            ] as const
          ).map(([idx, label]) => (
            <button
              key={idx}
              type="button"
              onClick={() => setStep(idx)}
              className={`min-h-[40px] sm:min-h-0 rounded-md px-2 sm:px-3 py-1.5 text-[11px] sm:text-xs font-medium leading-tight text-center transition-colors cursor-pointer ${
                step === idx
                  ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* STEP 1: DATASET PREP */}
      {step === 1 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-4 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-5">
            <div
              onClick={() => rawAudioInputRef.current?.click()}
              className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-[#2b3244] bg-[#0f1218] p-6 text-center hover:border-cyan-400/60"
            >
              <Upload className="mb-2 h-7 w-7 text-cyan-400" />
              <p className="text-xs font-medium text-zinc-200">{t.finetune.dropAudio}</p>
              <p className="mt-1 text-[11px] text-zinc-500">{t.finetune.dropAudioSub}</p>
              <input
                ref={rawAudioInputRef}
                type="file"
                multiple
                accept=".wav,.mp3,.flac,audio/*"
                className="hidden"
                onChange={(e) => {
                  const files = e.target.files;
                  if (files?.length) {
                    setUploadedAudio((prev) => [
                      ...prev,
                      ...Array.from(files).map((f) => f.name),
                    ]);
                  }
                }}
              />
            </div>

            <div className="space-y-1.5">
              {uploadedAudio.map((name, i) => (
                <div
                  key={`${name}-${i}`}
                  className="flex items-center justify-between rounded-lg border border-[#232836] bg-[#0e1117] px-3 py-1.5 text-xs text-zinc-300"
                >
                  <span className="flex items-center gap-2 truncate">
                    <FileAudio className="h-3.5 w-3.5 text-indigo-400" />
                    {name}
                  </span>
                  <span className="font-mono text-[10px] text-emerald-400">22.05kHz</span>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t.finetune.datasetLang}
                </label>
                <select
                  value={datasetLang}
                  onChange={(e) => setDatasetLang(e.target.value)}
                  className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                >
                  {LANGUAGES.filter((l) => l.code !== 'auto').map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-zinc-400">
                  {t.finetune.whisperModel}
                </label>
                <select
                  value={whisperModel}
                  onChange={(e) => setWhisperModel(e.target.value)}
                  className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                >
                  <option value="large-v3">large-v3 (Best)</option>
                  <option value="medium">medium</option>
                  <option value="small">small (Fast)</option>
                </select>
              </div>
            </div>

            {/* SSE progress bar */}
            <div className="rounded-lg border border-[#232836] bg-[#0e1117] p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-300">{datasetState.stage}</span>
                <span className="font-mono text-cyan-300 tabular-nums">
                  {datasetState.progress}%
                </span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all"
                  style={{ width: `${datasetState.progress}%` }}
                />
              </div>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <button
                type="button"
                disabled={datasetState.status === 'running'}
                onClick={startDatasetPrep}
                className="flex min-h-[40px] sm:min-h-0 flex-1 items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 py-2 text-xs font-semibold text-[#0a0c10] hover:brightness-110 disabled:opacity-50 cursor-pointer"
              >
                {datasetState.status === 'running' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                <span>
                  {datasetState.status === 'running'
                    ? t.finetune.preparing
                    : t.finetune.startPrep}
                </span>
              </button>

              {datasetState.dataset_zip_url && (
                <a
                  href={datasetState.dataset_zip_url}
                  download="dataset.zip"
                  className="flex items-center gap-1.5 rounded-lg border border-[#2a3142] bg-[#161b26] px-3 py-2 text-xs text-zinc-200 hover:border-cyan-400/50"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>dataset.zip</span>
                </a>
              )}
            </div>
          </div>

          {/* Right: Segmented Clips Preview */}
          <div className="flex flex-col justify-between rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-7">
            <div>
              <div className="flex items-center justify-between border-b border-[#242936] pb-3">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                  {t.finetune.segmentsPreview} ({datasetState.segments.length})
                </h2>
                <span className="font-mono text-xs text-emerald-300">
                  {t.finetune.totalAudio}: {datasetState.total_duration_sec.toFixed(1)}s
                </span>
              </div>

              <div className="mt-3 space-y-2">
                {datasetState.segments.map((seg) => (
                  <div
                    key={seg.id}
                    className="flex items-center justify-between gap-3 rounded-lg border border-[#222735] bg-[#161a24] px-3 py-2.5"
                  >
                    <div className="flex min-w-0 items-center gap-3">
                      <button
                        type="button"
                        onClick={() =>
                          onPlayTrack({
                            id: seg.id,
                            title: `Dataset Segment #${seg.index}`,
                            text: seg.text,
                            voice_id: seg.speaker,
                            voice_name: seg.speaker,
                            language: datasetLang,
                            duration_sec: seg.duration_sec,
                            audio_url: seg.audio_url,
                            created_at: new Date().toISOString(),
                            elapsed_ms: 0,
                            preset: 'natural',
                            postprocess: { denoise: false, resemble: false, rvc: false },
                            peaks: generateDeterministicPeaks(seg.id),
                          })
                        }
                        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25 cursor-pointer"
                      >
                        <Play className="h-3 w-3 translate-x-0.5 fill-current" />
                      </button>
                      <div className="min-w-0">
                        <p className="text-xs text-zinc-200">{seg.text}</p>
                        <p className="mt-0.5 font-mono text-[10px] text-zinc-500">
                          #{seg.index} · {seg.duration_sec.toFixed(1)}s · {seg.speaker}
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="mt-4 flex justify-end border-t border-[#242936] pt-3">
              <button
                type="button"
                onClick={() => setStep(2)}
                className="flex items-center gap-1.5 rounded-lg bg-indigo-500/20 px-4 py-2 text-xs font-semibold text-indigo-200 ring-1 ring-indigo-400/40 hover:bg-indigo-500/30 cursor-pointer"
              >
                <span>{t.finetune.proceedStep2}</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* STEP 2: TRAIN & OPTIMIZE */}
      {step === 2 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left: Hyperparameters & VRAM profiles */}
          <div className="space-y-4 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-4">
            {/* GPU / VRAM live badge */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/5 px-3 py-2">
              <div className="flex min-w-0 items-center gap-2">
                <Cpu className="h-4 w-4 shrink-0 text-emerald-400" />
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-zinc-100">{gpu.name}</p>
                  <p className="font-mono text-[10px] text-zinc-400">
                    VRAM: {gpu.vram_used_gb.toFixed(1)} / {gpu.vram_total_gb.toFixed(0)} GB · CUDA{' '}
                    {gpu.cuda_version ?? '12.4'}
                  </p>
                </div>
              </div>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                FP16
              </span>
            </div>

            {/* VRAM Profile buttons */}
            <div>
              <label className="mb-1.5 block text-[11px] font-medium text-zinc-400">
                {t.finetune.vramProfile}
              </label>
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    ['8gb', t.finetune.vram8],
                    ['12gb', t.finetune.vram12],
                    ['24gb', t.finetune.vram24],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => handleVramProfile(id)}
                    className={`min-h-[40px] sm:min-h-0 rounded-lg border px-1.5 sm:px-2 py-2 text-[11px] font-medium leading-tight text-center transition-colors cursor-pointer ${
                      trainConfig.vram_profile === id
                        ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                        : 'border-[#252b39] bg-[#0f1218] text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Training sliders */}
            <div className="space-y-3 text-xs">
              <RangeRow
                label={t.finetune.epochs}
                value={trainConfig.epochs}
                min={2}
                max={30}
                step={1}
                onChange={(v) => setTrainConfig((c) => ({ ...c, epochs: v }))}
              />
              <RangeRow
                label={t.finetune.batchSize}
                value={trainConfig.batch_size}
                min={1}
                max={16}
                step={1}
                onChange={(v) => setTrainConfig((c) => ({ ...c, batch_size: v }))}
              />
              <RangeRow
                label={t.finetune.gradAccum}
                value={trainConfig.grad_accum}
                min={8}
                max={252}
                step={4}
                onChange={(v) => setTrainConfig((c) => ({ ...c, grad_accum: v }))}
              />
              <RangeRow
                label={t.finetune.maxAudioSec}
                value={trainConfig.max_audio_sec}
                min={6}
                max={20}
                step={1}
                onChange={(v) => setTrainConfig((c) => ({ ...c, max_audio_sec: v }))}
              />
            </div>

            {/* Action buttons */}
            <div className="space-y-2 pt-1">
              <div className="flex gap-2">
                {trainState.status === 'running' ? (
                  <button
                    type="button"
                    onClick={stopTraining}
                    className="flex flex-1 items-center justify-center gap-2 rounded-lg border border-rose-500/50 bg-rose-500/15 py-2 text-xs font-semibold text-rose-200 hover:bg-rose-500/25 cursor-pointer"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    <span>{t.finetune.stopTrain}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={startTraining}
                    className="flex flex-1 items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 py-2 text-xs font-semibold text-[#0a0c10] hover:brightness-110 cursor-pointer"
                  >
                    <Play className="h-3.5 w-3.5 fill-current" />
                    <span>{t.finetune.startTrain}</span>
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={trainState.status === 'running' || trainState.status === 'optimizing'}
                onClick={handleOptimize}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-40 cursor-pointer"
              >
                {trainState.status === 'optimizing' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Zap className="h-3.5 w-3.5" />
                )}
                <span>
                  {trainState.status === 'optimizing'
                    ? t.finetune.optimizing
                    : trainState.status === 'optimized'
                      ? `${t.finetune.optimizedDone} (${trainState.optimized_size_gb?.toFixed(2)} GB)`
                      : t.finetune.optimizeModel}
                </span>
              </button>
            </div>
          </div>

          {/* Right: Live Loss Chart + Training Console */}
          <div className="flex flex-col gap-4 lg:col-span-8">
            {/* Live Loss Chart */}
            <div className="rounded-xl border border-[#242936] bg-[#13161d] p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                  {t.finetune.lossChart}
                </h2>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px]">
                  <span className="flex items-center gap-1.5 text-cyan-300">
                    <span className="h-2 w-2 rounded-full bg-cyan-400" />
                    train_loss:{' '}
                    {trainState.loss_history.at(-1)?.train_loss.toFixed(3) ?? '—'}
                  </span>
                  <span className="flex items-center gap-1.5 text-indigo-300">
                    <span className="h-2 w-2 rounded-full bg-indigo-400" />
                    eval_loss:{' '}
                    {trainState.loss_history.at(-1)?.eval_loss.toFixed(3) ?? '—'}
                  </span>
                  <span className="text-zinc-400">
                    Epoch {trainState.current_epoch}/{trainState.total_epochs}
                  </span>
                </div>
              </div>

              <LossSvgChart data={trainState.loss_history} />
            </div>

            {/* Live Console Log */}
            <div className="flex flex-1 flex-col rounded-xl border border-[#242936] bg-[#13161d] p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  <Terminal className="h-3.5 w-3.5 text-cyan-400" />
                  <span>{t.finetune.liveLog}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setStep(3)}
                  className="flex min-h-[36px] sm:min-h-0 items-center gap-1.5 rounded-lg bg-indigo-500/20 px-3 py-1 text-xs font-medium text-indigo-200 ring-1 ring-indigo-400/40 hover:bg-indigo-500/30 cursor-pointer"
                >
                  <span>{t.finetune.proceedStep3}</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
              <pre className="h-44 overflow-x-auto overflow-y-auto rounded-lg border border-[#222735] bg-[#0a0d12] p-3 font-mono text-[11px] leading-relaxed text-zinc-300 whitespace-pre-wrap break-all sm:whitespace-pre sm:break-normal">
                {trainState.logs.join('\n')}
              </pre>
            </div>
          </div>
        </div>
      )}

      {/* STEP 3: TEST & EXPORT */}
      {step === 3 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-7">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
              {t.finetune.testTitle}
            </h2>
            <textarea
              value={testText}
              onChange={(e) => setTestText(e.target.value)}
              rows={5}
              placeholder={t.finetune.testPlaceholder}
              className="w-full rounded-lg border border-[#242936] bg-[#0d1016] p-3 text-sm text-zinc-100 focus:border-cyan-400/60 focus:outline-none"
            />
            <button
              type="button"
              disabled={testing || !testText.trim()}
              onClick={handleRunTest}
              className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 px-4 py-2 text-xs font-semibold text-[#0a0c10] hover:brightness-110 disabled:opacity-50 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>{t.finetune.runTest}</span>
            </button>
          </div>

          <div className="space-y-4 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
              {t.finetune.exportTitle}
            </h2>
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">
                {t.finetune.modelName}
              </label>
              <input
                type="text"
                value={exportModelName}
                onChange={(e) => setExportModelName(e.target.value)}
                className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-3 py-2 font-mono text-xs text-zinc-100 focus:border-cyan-400/60 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <button
                type="button"
                disabled={exporting}
                onClick={() => handleExport('zip')}
                className="flex items-center justify-center gap-2 rounded-lg border border-[#2a3142] bg-[#161b26] py-2.5 text-xs font-medium text-zinc-200 hover:border-cyan-400/50 cursor-pointer"
              >
                <Archive className="h-4 w-4 text-indigo-400" />
                <span>{t.finetune.exportZip}</span>
              </button>
              <button
                type="button"
                disabled={exporting}
                onClick={() => handleExport('models')}
                className="flex items-center justify-center gap-2 rounded-lg bg-emerald-500/20 py-2.5 text-xs font-semibold text-emerald-200 ring-1 ring-emerald-400/40 hover:bg-emerald-500/30 cursor-pointer"
              >
                <FolderCheck className="h-4 w-4" />
                <span>{t.finetune.exportToModels}</span>
              </button>
            </div>

            {exportResult && (
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-200">
                <div className="flex items-center gap-1.5 font-semibold">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>{t.finetune.exportSuccess}</span>
                </div>
                <p className="mt-1 text-emerald-100/80">{exportResult.message}</p>
                {exportResult.download_url && (
                  <a
                    href={exportResult.download_url}
                    download={`${exportResult.model_name}.zip`}
                    className="mt-2 inline-flex items-center gap-1.5 rounded bg-emerald-500/20 px-2.5 py-1 font-mono text-[11px] text-emerald-100 hover:bg-emerald-500/30"
                  >
                    <Download className="h-3.5 w-3.5" />
                    {exportResult.model_name}.zip
                  </a>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

const RangeRow: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}> = ({ label, value, min, max, step, onChange }) => (
  <div>
    <div className="mb-1 flex justify-between text-[11px]">
      <span className="text-zinc-400">{label}</span>
      <span className="font-mono text-zinc-200 tabular-nums">{value}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="studio-slider w-full"
    />
  </div>
);

const LossSvgChart: React.FC<{ data: LossPoint[] }> = ({ data }) => {
  const width = 520;
  const height = 210;
  const padX = 40;
  const padY = 20;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  if (!data.length) {
    return (
      <div className="flex h-44 items-center justify-center rounded-lg bg-[#0d1016] text-xs text-zinc-500">
        No training metrics yet
      </div>
    );
  }

  const maxLoss = Math.max(3.2, ...data.map((d) => Math.max(d.train_loss, d.eval_loss)));
  const minLoss = Math.max(0, Math.min(...data.map((d) => Math.min(d.train_loss, d.eval_loss))) - 0.3);
  const spanY = Math.max(0.5, maxLoss - minLoss);

  const xFor = (i: number) =>
    data.length === 1 ? padX + innerW / 2 : padX + (i / (data.length - 1)) * innerW;
  const yFor = (val: number) => padY + innerH - ((val - minLoss) / spanY) * innerH;

  const trainPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(d.train_loss).toFixed(1)}`)
    .join(' ');
  const evalPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(d.eval_loss).toFixed(1)}`)
    .join(' ');

  const areaPath = `${trainPath} L ${xFor(data.length - 1).toFixed(1)} ${(padY + innerH).toFixed(1)} L ${xFor(0).toFixed(1)} ${(padY + innerH).toFixed(1)} Z`;
  const labelStride = data.length > 8 ? Math.ceil(data.length / 6) : 1;

  return (
    <div className="overflow-hidden rounded-lg border border-[#222735] bg-[#0b0e14] p-2">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-48 w-full sm:h-44" preserveAspectRatio="xMidYMid meet">
        <defs>
          <linearGradient id="lossFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.24" />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* Horizontal grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((r) => {
          const y = padY + innerH * r;
          const labelVal = (maxLoss - spanY * r).toFixed(1);
          return (
            <g key={r}>
              <line x1={padX} y1={y} x2={width - padX} y2={y} stroke="#1d2230" strokeWidth="1" />
              <text
                x={padX - 6}
                y={y + 4}
                textAnchor="end"
                fill="#94a3b8"
                fontSize="11"
                fontFamily="monospace"
              >
                {labelVal}
              </text>
            </g>
          );
        })}

        <path d={areaPath} fill="url(#lossFill)" />
        <path
          d={evalPath}
          fill="none"
          stroke="#818cf8"
          strokeWidth="2.2"
          strokeDasharray="4 3"
          strokeLinecap="round"
        />
        <path d={trainPath} fill="none" stroke="#22d3ee" strokeWidth="2.6" strokeLinecap="round" />

        {data.map((d, i) => (
          <g key={d.step}>
            <circle cx={xFor(i)} cy={yFor(d.train_loss)} r="3.6" fill="#22d3ee" />
            <circle cx={xFor(i)} cy={yFor(d.eval_loss)} r="3.1" fill="#818cf8" />
            {(i % labelStride === 0 || i === data.length - 1) && (
              <text
                x={xFor(i)}
                y={height - 4}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize="11"
                fontFamily="monospace"
              >
                E{d.epoch}
              </text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
};
