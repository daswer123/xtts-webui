import React, { useRef, useState } from 'react';
import {
  Archive,
  CheckCircle2,
  FileCode2,
  FileText,
  FolderUp,
  Loader2,
  Play,
  RefreshCw,
  Square,
  Subtitles,
  Trash2,
  XCircle,
} from 'lucide-react';
import type { AudioTrack, BatchFileItem, BatchJob, VoiceItem } from '../types/api';
import { LANGUAGES, SAMPLE_BATCH_ITEMS } from '../api/mockData';
import { generateDeterministicPeaks } from '../api/mockAudio';
import { apiClient } from '../api/client';
import { useI18n } from '../i18n/useI18n';

interface BatchViewProps {
  voices: VoiceItem[];
  onPlayTrack: (track: AudioTrack) => void;
}

export const BatchView: React.FC<BatchViewProps> = ({ voices, onPlayTrack }) => {
  const { t } = useI18n();
  const [items, setItems] = useState<BatchFileItem[]>(SAMPLE_BATCH_ITEMS);
  const [voiceId, setVoiceId] = useState(voices[0]?.id ?? 'claribel');
  const [language, setLanguage] = useState('auto');
  const [syncSubtitles, setSyncSubtitles] = useState(true);
  const [jobStatus, setJobStatus] = useState<BatchJob['status']>('idle');
  const [zipUrl, setZipUrl] = useState<string | undefined>(undefined);
  const [dragActive, setDragActive] = useState(false);

  const cancelRef = useRef<(() => void) | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const addFiles = (files: FileList | null) => {
    if (!files?.length) return;
    const added: BatchFileItem[] = [];
    for (const f of Array.from(files)) {
      const ext = f.name.split('.').pop()?.toLowerCase();
      if (ext === 'txt' || ext === 'srt' || ext === 'ass') {
        added.push({
          id: `batch-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          filename: f.name,
          format: ext,
          segments: Math.max(4, Math.min(80, Math.round(f.size / 140) || 16)),
          progress: 0,
          status: 'queued',
        });
      }
    }
    if (added.length) {
      setItems((prev) => [...prev, ...added]);
      setZipUrl(undefined);
    }
  };

  const handleStart = (onlyRetry = false) => {
    if (!items.length) return;
    const nextItems = items.map((it) => {
      if (onlyRetry) {
        return it.status === 'error' || it.status === 'cancelled'
          ? { ...it, status: 'queued' as const, progress: 0 }
          : it;
      }
      return { ...it, status: 'queued' as const, progress: 0, output_url: undefined };
    });
    setItems(nextItems);
    setZipUrl(undefined);
    cancelRef.current?.();
    cancelRef.current = apiClient.startBatch(
      nextItems,
      { voice_id: voiceId, language, sync_subtitles: syncSubtitles },
      (job) => {
        setJobStatus(job.status);
        setItems(job.items);
        if (job.zip_url) setZipUrl(job.zip_url);
      },
    );
  };

  const handleCancel = () => {
    cancelRef.current?.();
    cancelRef.current = null;
  };

  const overallProgress = items.length
    ? Math.round(items.reduce((acc, it) => acc + it.progress, 0) / items.length)
    : 0;
  const hasRetryable = items.some((i) => i.status === 'error' || i.status === 'cancelled');

  return (
    <div className="mx-auto max-w-[1400px] space-y-3.5 sm:space-y-4 p-3 sm:p-4">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-start justify-between gap-3 sm:gap-4 rounded-xl border border-[#242936] bg-[#13161d] p-3.5 sm:p-4">
        <div className="min-w-0">
          <h1 className="text-base font-semibold text-zinc-100">{t.batch.title}</h1>
          <p className="mt-0.5 text-xs text-zinc-400">{t.batch.subtitle}</p>
        </div>

        <div className="flex w-full sm:w-auto flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setItems(SAMPLE_BATCH_ITEMS.map((x) => ({ ...x, progress: 0, status: 'queued' })));
              setJobStatus('idle');
              setZipUrl(undefined);
            }}
            className="min-h-[38px] sm:min-h-0 flex-1 sm:flex-none rounded-lg border border-[#2a3142] bg-[#161b26] px-3 py-1.5 text-xs text-zinc-300 hover:border-zinc-500 cursor-pointer"
          >
            {t.batch.addSampleFiles}
          </button>

          {jobStatus === 'running' ? (
            <button
              type="button"
              onClick={handleCancel}
              className="flex min-h-[38px] sm:min-h-0 flex-1 sm:flex-none items-center justify-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/15 px-3.5 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/25 cursor-pointer"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>{t.batch.cancelBatch}</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={!items.length}
              onClick={() => handleStart(false)}
              className="flex min-h-[38px] sm:min-h-0 flex-1 sm:flex-none items-center justify-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 px-4 py-1.5 text-xs font-semibold text-[#0a0c10] hover:brightness-110 disabled:opacity-40 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>{t.batch.startBatch}</span>
            </button>
          )}

          {hasRetryable && jobStatus !== 'running' && (
            <button
              type="button"
              onClick={() => handleStart(true)}
              className="flex min-h-[38px] sm:min-h-0 items-center justify-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>{t.batch.retryFailed}</span>
            </button>
          )}

          {zipUrl && (
            <a
              href={zipUrl}
              download="xtts-batch-output.zip"
              className="flex min-h-[38px] sm:min-h-0 items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25"
            >
              <Archive className="h-3.5 w-3.5" />
              <span>{t.batch.downloadZip}</span>
            </a>
          )}
        </div>
      </div>

      {/* Config Row + Dropzone */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            addFiles(e.dataTransfer.files);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors lg:col-span-7 ${
            dragActive
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-[#293040] bg-[#13161d] hover:border-indigo-400/50'
          }`}
        >
          <FolderUp className="mb-2 h-8 w-8 text-indigo-400" />
          <p className="text-sm font-medium text-zinc-200">{t.batch.dropzoneTitle}</p>
          <p className="mt-1 text-xs text-zinc-500">{t.batch.dropzoneSub}</p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".txt,.srt,.ass"
            className="hidden"
            onChange={(e) => addFiles(e.target.files)}
          />
        </div>

        <div className="space-y-3 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">{t.batch.voice}</label>
              <select
                value={voiceId}
                onChange={(e) => setVoiceId(e.target.value)}
                className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-xs text-zinc-200"
              >
                {voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-zinc-400">{t.batch.language}</label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-xs text-zinc-200"
              >
                {LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <label className="flex cursor-pointer items-start justify-between gap-3 rounded-lg border border-[#232836] bg-[#0f1218] p-3">
            <div>
              <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
                <Subtitles className="h-3.5 w-3.5 text-cyan-400" />
                <span>{t.batch.syncSubtitles}</span>
              </div>
              <p className="mt-0.5 text-[11px] text-zinc-500">{t.batch.syncSubtitlesDesc}</p>
            </div>
            <input
              type="checkbox"
              checked={syncSubtitles}
              onChange={(e) => setSyncSubtitles(e.target.checked)}
              className="mt-0.5 accent-cyan-400"
            />
          </label>
        </div>
      </div>

      {/* Queue List */}
      <div className="rounded-xl border border-[#242936] bg-[#13161d]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#242936] px-3.5 sm:px-4 py-3">
          <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
            <span className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
              SSE Queue ({items.length})
            </span>
            <div className="flex items-center gap-2">
              <div className="h-1.5 w-20 sm:w-32 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all"
                  style={{ width: `${overallProgress}%` }}
                />
              </div>
              <span className="font-mono text-[11px] text-cyan-300 tabular-nums">
                {overallProgress}%
              </span>
            </div>
          </div>

          {items.length > 0 && jobStatus !== 'running' && (
            <button
              type="button"
              onClick={() => {
                setItems([]);
                setZipUrl(undefined);
              }}
              className="text-xs text-zinc-500 hover:text-rose-400 cursor-pointer"
            >
              {t.batch.clearQueue}
            </button>
          )}
        </div>

        <div className="divide-y divide-[#1f2431] p-2">
          {items.length === 0 ? (
            <div className="py-10 text-center text-xs text-zinc-500">{t.batch.emptyQueue}</div>
          ) : (
            items.map((item) => (
              <div
                key={item.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-lg px-3 py-2.5 hover:bg-[#181c26]"
              >
                <div className="flex min-w-0 flex-1 items-center gap-3">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#1b202d] text-indigo-300">
                    {item.format === 'txt' ? (
                      <FileText className="h-4 w-4" />
                    ) : (
                      <FileCode2 className="h-4 w-4 text-cyan-400" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate text-xs font-medium text-zinc-100">
                        {item.filename}
                      </span>
                      <span className="rounded bg-[#0e1117] px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-400">
                        .{item.format}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-500">
                        {item.segments} {t.batch.segments}
                      </span>
                    </div>
                    <div className="mt-1.5 flex items-center gap-2">
                      <div className="h-1.5 flex-1 max-w-md overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className={`h-full rounded-full transition-all ${
                            item.status === 'done'
                              ? 'bg-emerald-400'
                              : item.status === 'error'
                                ? 'bg-rose-400'
                                : 'bg-cyan-400'
                          }`}
                          style={{ width: `${item.progress}%` }}
                        />
                      </div>
                      <span className="font-mono text-[10px] text-zinc-400 tabular-nums w-8">
                        {item.progress}%
                      </span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <StatusBadge status={item.status} label={t.batch.status[item.status]} />
                  {item.output_url && (
                    <button
                      type="button"
                      onClick={() =>
                        onPlayTrack({
                          id: item.id,
                          title: item.filename,
                          text: `Batch render (${item.segments} segments)`,
                          voice_id: voiceId,
                          voice_name: voices.find((v) => v.id === voiceId)?.name ?? voiceId,
                          language,
                          duration_sec: item.duration_sec ?? 4.0,
                          audio_url: item.output_url!,
                          created_at: new Date().toISOString(),
                          elapsed_ms: 0,
                          preset: 'natural',
                          postprocess: { denoise: false, resemble: false, rvc: false },
                          peaks: generateDeterministicPeaks(item.id),
                        })
                      }
                      className="rounded-md border border-[#2a3142] bg-[#10131a] p-1.5 text-cyan-300 hover:border-cyan-400/60 cursor-pointer"
                      title="Play output"
                    >
                      <Play className="h-3.5 w-3.5 fill-current" />
                    </button>
                  )}
                  {jobStatus !== 'running' && (
                    <button
                      type="button"
                      onClick={() => setItems((prev) => prev.filter((x) => x.id !== item.id))}
                      className="rounded-md p-1.5 text-zinc-500 hover:text-rose-400 cursor-pointer"
                      title="Remove from queue"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};

const StatusBadge: React.FC<{ status: BatchFileItem['status']; label: string }> = ({
  status,
  label,
}) => {
  if (status === 'done') {
    return (
      <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
        <CheckCircle2 className="h-3 w-3" />
        {label}
      </span>
    );
  }
  if (status === 'processing') {
    return (
      <span className="inline-flex items-center gap-1 rounded-md bg-cyan-500/15 px-2 py-0.5 text-[11px] font-medium text-cyan-300">
        <Loader2 className="h-3 w-3 animate-spin" />
        {label}
      </span>
    );
  }
  if (status === 'error' || status === 'cancelled') {
    return (
      <span className="inline-flex items-center gap-1 rounded-md bg-rose-500/15 px-2 py-0.5 text-[11px] font-medium text-rose-300">
        <XCircle className="h-3 w-3" />
        {label}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-md bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-400">
      {label}
    </span>
  );
};
