import React, { useMemo, useRef, useState } from 'react';
import {
  Check,
  Clock,
  Download,
  FileText,
  Mic,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Radio,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import type {
  AudioTrack,
  Capabilities,
  PostProcessConfig,
  PresetName,
  SynthesisParams,
  VoiceItem,
} from '../types/api';
import { LANGUAGES, RVC_MODELS } from '../api/mockData';
import { generateDeterministicPeaks } from '../api/mockAudio';
import { useI18n } from '../i18n/useI18n';

interface StudioViewProps {
  voices: VoiceItem[];
  history: AudioTrack[];
  capabilities: Capabilities;
  onSynthesize: (params: SynthesisParams, preset: PresetName, stream: boolean) => Promise<void>;
  onUploadVoice: (file: File, name?: string) => Promise<void>;
  onDeleteVoice: (voiceId: string) => Promise<void>;
  onPlayTrack: (track: AudioTrack) => void;
  onClearHistory: () => void;
  synthesizing: boolean;
}

const PRESET_VALUES: Record<
  Exclude<PresetName, 'custom'>,
  { speed: number; temperature: number; top_k: number; top_p: number; repetition_penalty: number; length_penalty: number }
> = {
  natural: {
    speed: 1.0,
    temperature: 0.72,
    top_k: 50,
    top_p: 0.85,
    repetition_penalty: 2.0,
    length_penalty: 1.0,
  },
  expressive: {
    speed: 1.04,
    temperature: 0.88,
    top_k: 65,
    top_p: 0.92,
    repetition_penalty: 1.8,
    length_penalty: 1.05,
  },
  stable: {
    speed: 0.98,
    temperature: 0.55,
    top_k: 35,
    top_p: 0.75,
    repetition_penalty: 2.4,
    length_penalty: 1.0,
  },
};

export const StudioView: React.FC<StudioViewProps> = ({
  voices,
  history,
  capabilities,
  onSynthesize,
  onUploadVoice,
  onDeleteVoice,
  onPlayTrack,
  onClearHistory,
  synthesizing,
}) => {
  const { t } = useI18n();
  const [text, setText] = useState(
    'Welcome to XTTS Studio v2. Drop any reference voice clip, fine-tune the prosody sliders on the right, and press Ctrl+Enter for instant neural speech synthesis.',
  );
  const [selectedVoiceId, setSelectedVoiceId] = useState<string>(voices[0]?.id ?? 'claribel');
  const [voiceFilter, setVoiceFilter] = useState<'all' | 'builtin' | 'custom'>('all');
  const [voiceSearch, setVoiceSearch] = useState('');
  const [streamMode, setStreamMode] = useState(true);
  const [paramsOpen, setParamsOpen] = useState(true);
  const [mobileDrawer, setMobileDrawer] = useState<'none' | 'params' | 'history'>('none');
  const [preset, setPreset] = useState<PresetName>('natural');

  const [language, setLanguage] = useState('auto');
  const [speed, setSpeed] = useState(1.0);
  const [temperature, setTemperature] = useState(0.72);
  const [topK, setTopK] = useState(50);
  const [topP, setTopP] = useState(0.85);
  const [repetitionPenalty, setRepetitionPenalty] = useState(2.0);
  const [lengthPenalty, setLengthPenalty] = useState(1.0);
  const [textSplitting, setTextSplitting] = useState(true);
  const [postprocess, setPostprocess] = useState<PostProcessConfig>({
    denoise: true,
    resemble: false,
    rvc: false,
    rvc_model: RVC_MODELS[0],
    rvc_pitch: 0,
  });

  const [txtDragActive, setTxtDragActive] = useState(false);
  const [voiceDragActive, setVoiceDragActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const voiceFileInputRef = useRef<HTMLInputElement | null>(null);

  const filteredVoices = useMemo(() => {
    const q = voiceSearch.trim().toLowerCase();
    return voices.filter((v) => {
      if (voiceFilter !== 'all' && v.kind !== voiceFilter) return false;
      if (!q) return true;
      return (
        v.name.toLowerCase().includes(q) ||
        v.language.toLowerCase().includes(q) ||
        v.tags.some((tg) => tg.toLowerCase().includes(q))
      );
    });
  }, [voices, voiceFilter, voiceSearch]);

  const activeVoice = voices.find((v) => v.id === selectedVoiceId) ?? voices[0];

  const wordsCount = useMemo(() => {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }, [text]);
  const estSeconds = Math.max(0, Math.round((text.trim().length / 16.5) / speed));

  const applyPreset = (name: Exclude<PresetName, 'custom'>) => {
    const p = PRESET_VALUES[name];
    setPreset(name);
    setSpeed(p.speed);
    setTemperature(p.temperature);
    setTopK(p.top_k);
    setTopP(p.top_p);
    setRepetitionPenalty(p.repetition_penalty);
    setLengthPenalty(p.length_penalty);
  };

  const triggerSynthesize = async () => {
    if (!text.trim() || !activeVoice || synthesizing) return;
    await onSynthesize(
      {
        text: text.trim(),
        voice_id: activeVoice.id,
        language,
        speed,
        temperature,
        top_k: topK,
        top_p: topP,
        repetition_penalty: repetitionPenalty,
        length_penalty: lengthPenalty,
        enable_text_splitting: textSplitting,
        postprocess,
      },
      preset,
      streamMode && capabilities.streaming,
    );
  };

  const handleTxtDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setTxtDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (file.name.endsWith('.txt') || file.type.startsWith('text/')) {
      const content = await file.text();
      setText(content);
    }
  };

  const handleVoiceFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    for (const f of Array.from(files)) {
      if (/\.(wav|mp3|flac|ogg|m4a)$/i.test(f.name) || f.type.startsWith('audio/')) {
        await onUploadVoice(f);
      }
    }
  };

  const toggleMicRecording = async () => {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      recordedChunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) recordedChunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(recordedChunksRef.current, { type: 'audio/webm' });
        const file = new File([blob], `mic-voice-${Date.now().toString().slice(-4)}.webm`, {
          type: 'audio/webm',
        });
        await onUploadVoice(file, `Mic Recording ${new Date().toLocaleTimeString()}`);
      };
      mediaRecorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch {
      // Fallback in headless/no-mic environment: create a demo recorded voice
      const demoFile = new File(['demo-mic-pcm'], `mic-sample-${Date.now().toString().slice(-4)}.wav`, {
        type: 'audio/wav',
      });
      await onUploadVoice(demoFile, `Mic Sample ${new Date().toLocaleTimeString()}`);
    }
  };

  const previewVoice = (voice: VoiceItem) => {
    onPlayTrack({
      id: `preview-${voice.id}`,
      title: `Voice Preview · ${voice.name}`,
      text: voice.tags.join(', '),
      voice_id: voice.id,
      voice_name: voice.name,
      language: voice.language,
      duration_sec: voice.duration_sec,
      audio_url: voice.sample_url,
      created_at: voice.created_at,
      elapsed_ms: 0,
      preset: 'natural',
      postprocess: { denoise: false, resemble: false, rvc: false },
      peaks: generateDeterministicPeaks(voice.id),
    });
  };

  const paramsBody = (
    <div className="space-y-4 p-3.5 text-xs">
      {/* Presets */}
      <div>
        <label className="mb-1.5 block text-[11px] font-medium text-zinc-400">
          {t.studio.presets}
        </label>
        <div className="grid grid-cols-3 gap-1.5">
          {(
            [
              ['natural', t.studio.presetNatural],
              ['expressive', t.studio.presetExpressive],
              ['stable', t.studio.presetStable],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => applyPreset(key)}
              className={`min-h-[38px] lg:min-h-0 rounded-lg border py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
                preset === key
                  ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                  : 'border-[#252b39] bg-[#0f1218] text-zinc-400 hover:border-zinc-600 hover:text-zinc-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Language */}
      <div>
        <label className="mb-1.5 block text-[11px] font-medium text-zinc-400">
          {t.studio.language}
        </label>
        <select
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
          className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-2 lg:py-1.5 text-xs text-zinc-200 focus:border-cyan-400/60 focus:outline-none"
        >
          {LANGUAGES.map((l) => (
            <option key={l.code} value={l.code}>
              {l.code === 'auto' ? t.studio.autoDetect : l.label}
            </option>
          ))}
        </select>
      </div>

      {/* Sliders */}
      <div className="space-y-3">
        <SliderControl
          label={t.studio.speed}
          value={speed}
          min={0.5}
          max={2.0}
          step={0.05}
          suffix="x"
          onChange={(v) => {
            setSpeed(v);
            setPreset('custom');
          }}
        />
        <SliderControl
          label={t.studio.temperature}
          value={temperature}
          min={0.1}
          max={1.2}
          step={0.01}
          onChange={(v) => {
            setTemperature(v);
            setPreset('custom');
          }}
        />
        <SliderControl
          label={t.studio.topK}
          value={topK}
          min={10}
          max={100}
          step={1}
          onChange={(v) => {
            setTopK(v);
            setPreset('custom');
          }}
        />
        <SliderControl
          label={t.studio.topP}
          value={topP}
          min={0.1}
          max={1.0}
          step={0.01}
          onChange={(v) => {
            setTopP(v);
            setPreset('custom');
          }}
        />
        <SliderControl
          label={t.studio.repetitionPenalty}
          value={repetitionPenalty}
          min={1.0}
          max={10.0}
          step={0.1}
          onChange={(v) => {
            setRepetitionPenalty(v);
            setPreset('custom');
          }}
        />
        <SliderControl
          label={t.studio.lengthPenalty}
          value={lengthPenalty}
          min={0.5}
          max={2.0}
          step={0.05}
          onChange={(v) => {
            setLengthPenalty(v);
            setPreset('custom');
          }}
        />
      </div>

      <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[#232836] bg-[#0f1218] px-3 py-2.5 lg:py-2">
        <span className="text-[11px] text-zinc-300">{t.studio.textSplitting}</span>
        <input
          type="checkbox"
          checked={textSplitting}
          onChange={(e) => setTextSplitting(e.target.checked)}
          className="accent-cyan-400"
        />
      </label>

      {/* Post-Processing */}
      <div className="space-y-2 border-t border-[#242936] pt-3">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
          <Wand2 className="h-3.5 w-3.5 text-indigo-400" />
          <span>{t.studio.postprocess}</span>
        </div>

        <ToggleRow
          label={t.studio.denoise}
          checked={postprocess.denoise}
          onChange={(checked) => setPostprocess((p) => ({ ...p, denoise: checked }))}
        />
        {capabilities.resemble && (
          <ToggleRow
            label={t.studio.resemble}
            checked={postprocess.resemble}
            onChange={(checked) => setPostprocess((p) => ({ ...p, resemble: checked }))}
          />
        )}
        {capabilities.rvc && (
          <>
            <ToggleRow
              label={t.studio.rvc}
              checked={postprocess.rvc}
              onChange={(checked) => setPostprocess((p) => ({ ...p, rvc: checked }))}
            />
            {postprocess.rvc && (
              <div className="space-y-2 rounded-lg border border-indigo-500/25 bg-indigo-500/5 p-2.5">
                <div>
                  <label className="mb-1 block text-[10px] text-zinc-400">
                    {t.studio.rvcModel}
                  </label>
                  <select
                    value={postprocess.rvc_model}
                    onChange={(e) =>
                      setPostprocess((p) => ({ ...p, rvc_model: e.target.value }))
                    }
                    className="w-full rounded border border-[#2a3142] bg-[#0e1117] px-2 py-1.5 text-[11px] text-zinc-200"
                  >
                    {RVC_MODELS.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
                <SliderControl
                  label={t.studio.rvcPitch}
                  value={postprocess.rvc_pitch ?? 0}
                  min={-12}
                  max={12}
                  step={1}
                  onChange={(v) => setPostprocess((p) => ({ ...p, rvc_pitch: v }))}
                />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );

  const historyBody = (
    <div className="divide-y divide-[#1f2431] p-2">
      {history.length === 0 ? (
        <div className="py-10 text-center text-xs text-zinc-500">{t.studio.historyEmpty}</div>
      ) : (
        history.map((item) => (
          <div
            key={item.id}
            className="flex items-center justify-between gap-2.5 sm:gap-3 rounded-lg px-2.5 sm:px-3 py-2.5 transition-colors hover:bg-[#181c26]"
          >
            <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
              <button
                type="button"
                onClick={() => onPlayTrack(item)}
                className="flex h-9 w-9 sm:h-8 sm:w-8 shrink-0 items-center justify-center rounded-full bg-indigo-500/15 text-cyan-300 ring-1 ring-indigo-400/30 hover:bg-indigo-500/25 cursor-pointer"
                aria-label="Play take"
              >
                <Play className="h-3.5 w-3.5 translate-x-0.5 fill-current" />
              </button>
              <div className="min-w-0">
                <p className="truncate text-xs font-medium text-zinc-100">{item.text}</p>
                <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[10px] text-zinc-400">
                  <span className="text-indigo-300">{item.voice_name}</span>
                  <span>·</span>
                  <span className="uppercase">{item.language}</span>
                  <span>·</span>
                  <span>{item.duration_sec.toFixed(1)}s</span>
                  <span>·</span>
                  <span>{item.elapsed_ms}ms</span>
                  <span className="rounded bg-[#1e2433] px-1.5 py-0.5 text-zinc-300">
                    {item.preset}
                  </span>
                  {item.postprocess.denoise && (
                    <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                      Denoise
                    </span>
                  )}
                  {item.postprocess.resemble && (
                    <span className="rounded bg-cyan-500/10 px-1.5 py-0.5 text-cyan-300">
                      Resemble
                    </span>
                  )}
                  {item.postprocess.rvc && (
                    <span className="rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-300">
                      RVC
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setText(item.text);
                  setMobileDrawer('none');
                }}
                className="flex h-8 w-8 sm:h-auto sm:w-auto items-center justify-center rounded-md border border-[#282f3f] bg-[#10131a] p-1.5 text-zinc-400 hover:border-zinc-500 hover:text-zinc-100 cursor-pointer"
                title={t.studio.reuseParams}
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
              <a
                href={item.audio_url}
                download={`${item.id}.wav`}
                className="flex h-8 w-8 sm:h-auto sm:w-auto items-center justify-center rounded-md border border-[#282f3f] bg-[#10131a] p-1.5 text-zinc-400 hover:border-cyan-400/50 hover:text-cyan-300"
                title={t.studio.downloadWav}
              >
                <Download className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>
        ))
      )}
    </div>
  );

  return (
    <div className="mx-auto grid max-w-[1600px] grid-cols-1 gap-3.5 sm:gap-4 p-3 sm:p-4 lg:grid-cols-12">
      {/* Left Column on desktop / Below Editor on mobile: Voice Library */}
      <aside className="order-2 flex flex-col rounded-xl border border-[#242936] bg-[#13161d] lg:order-1 lg:col-span-3">
        <div className="flex items-center justify-between border-b border-[#242936] px-3.5 py-3">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
            {t.studio.voicesTitle}
          </h2>
          <span className="rounded-full bg-[#1d2230] px-2 py-0.5 font-mono text-[11px] text-zinc-400">
            {voices.length}
          </span>
        </div>

        <div className="space-y-2.5 p-3">
          {/* Search */}
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-zinc-500" />
            <input
              type="text"
              value={voiceSearch}
              onChange={(e) => setVoiceSearch(e.target.value)}
              placeholder={t.studio.searchVoices}
              className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] py-2 lg:py-1.5 pl-8 pr-3 text-xs text-zinc-200 placeholder-zinc-500 focus:border-cyan-400/60 focus:outline-none"
            />
          </div>

          {/* Filter pills */}
          <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#0e1117] p-1">
            {(
              [
                ['all', t.studio.allVoices],
                ['builtin', t.studio.builtinVoices],
                ['custom', t.studio.customVoices],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setVoiceFilter(k)}
                className={`min-h-[34px] lg:min-h-0 rounded-md py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  voiceFilter === k
                    ? 'bg-[#1d2332] text-cyan-200'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Upload / Mic actions */}
          <div className="grid grid-cols-2 gap-2">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setVoiceDragActive(true);
              }}
              onDragLeave={() => setVoiceDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setVoiceDragActive(false);
                handleVoiceFiles(e.dataTransfer.files);
              }}
              onClick={() => voiceFileInputRef.current?.click()}
              className={`flex min-h-[52px] cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-2 py-2 text-center transition-colors ${
                voiceDragActive
                  ? 'border-cyan-400 bg-cyan-500/10 text-cyan-200'
                  : 'border-[#2c3345] bg-[#0f1218] text-zinc-400 hover:border-indigo-400/60 hover:text-zinc-200'
              }`}
            >
              <Upload className="mb-1 h-3.5 w-3.5 text-indigo-400" />
              <span className="text-[10px] leading-tight">{t.studio.uploadVoice}</span>
              <input
                ref={voiceFileInputRef}
                type="file"
                accept=".wav,.mp3,.flac,.ogg,.m4a,audio/*"
                multiple
                className="hidden"
                onChange={(e) => handleVoiceFiles(e.target.files)}
              />
            </div>

            <button
              type="button"
              onClick={toggleMicRecording}
              className={`flex min-h-[52px] flex-col items-center justify-center rounded-lg border px-2 py-2 text-center transition-colors cursor-pointer ${
                recording
                  ? 'border-rose-500/60 bg-rose-500/15 text-rose-300'
                  : 'border-[#2c3345] bg-[#0f1218] text-zinc-400 hover:border-cyan-400/60 hover:text-zinc-200'
              }`}
            >
              {recording ? (
                <Square className="mb-1 h-3.5 w-3.5 animate-pulse fill-current text-rose-400" />
              ) : (
                <Mic className="mb-1 h-3.5 w-3.5 text-cyan-400" />
              )}
              <span className="text-[10px] leading-tight">
                {recording ? t.studio.stopRec : t.studio.recordMic}
              </span>
            </button>
          </div>
        </div>

        {/* Voice cards */}
        <div className="flex-1 space-y-1.5 overflow-y-auto px-3 pb-3 max-h-[360px] lg:max-h-[520px]">
          {filteredVoices.map((voice) => {
            const isSelected = voice.id === activeVoice?.id;
            return (
              <div
                key={voice.id}
                onClick={() => setSelectedVoiceId(voice.id)}
                className={`group flex items-center justify-between gap-2 rounded-lg border p-2.5 transition-all cursor-pointer ${
                  isSelected
                    ? 'border-indigo-400/50 bg-indigo-500/10 ring-1 ring-indigo-500/20'
                    : 'border-[#222735] bg-[#161a23] hover:border-[#323a4f]'
                }`}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate text-xs font-medium text-zinc-100">
                      {voice.name}
                    </span>
                    {isSelected && <Check className="h-3.5 w-3.5 shrink-0 text-cyan-400" />}
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-1">
                    <span className="rounded bg-[#0e1117] px-1.5 py-0.5 font-mono text-[10px] uppercase text-cyan-300">
                      {voice.language}
                    </span>
                    <span className="rounded bg-[#0e1117] px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                      {voice.duration_sec.toFixed(1)}s
                    </span>
                    {voice.tags.slice(0, 2).map((tg) => (
                      <span
                        key={tg}
                        className="rounded bg-zinc-800/80 px-1.5 py-0.5 text-[10px] text-zinc-400"
                      >
                        {tg}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      previewVoice(voice);
                    }}
                    className="flex h-8 w-8 lg:h-7 lg:w-7 items-center justify-center rounded-md border border-[#2a3142] bg-[#10131a] text-zinc-300 hover:border-cyan-400/50 hover:text-cyan-300 cursor-pointer"
                    title={t.studio.previewVoice}
                  >
                    <Play className="h-3 w-3 translate-x-0.5 fill-current" />
                  </button>
                  {voice.kind === 'custom' && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteVoice(voice.id);
                      }}
                      className="flex h-8 w-8 lg:h-7 lg:w-7 items-center justify-center rounded-md border border-transparent text-zinc-500 opacity-100 lg:opacity-0 transition-opacity hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-400 group-hover:opacity-100 cursor-pointer"
                      title="Delete custom voice"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Center Column on desktop / Top on mobile: Script Editor + Generation History */}
      <section
        className={`order-1 flex flex-col gap-4 lg:order-2 ${paramsOpen ? 'lg:col-span-6' : 'lg:col-span-9'}`}
      >
        {/* Editor Card */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setTxtDragActive(true);
          }}
          onDragLeave={() => setTxtDragActive(false)}
          onDrop={handleTxtDrop}
          className={`rounded-xl border bg-[#13161d] transition-colors ${
            txtDragActive ? 'border-cyan-400 ring-1 ring-cyan-400/30' : 'border-[#242936]'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#242936] px-3.5 sm:px-4 py-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <FileText className="h-4 w-4 shrink-0 text-indigo-400" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300 whitespace-nowrap">
                {t.studio.editorTitle}
              </h2>
              {activeVoice && (
                <span className="max-w-[130px] sm:max-w-none truncate rounded-md bg-indigo-500/15 px-2 py-0.5 text-[11px] text-indigo-200">
                  {activeVoice.name}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5 sm:gap-2">
              <span className="hidden text-[11px] text-zinc-500 xl:inline">
                {t.studio.dropTxtHint}
              </span>

              {/* Mobile / Tablet Sheet Triggers (< lg) */}
              <button
                type="button"
                onClick={() => setMobileDrawer('history')}
                className="flex min-h-[36px] items-center gap-1.5 rounded-lg border border-[#282f3f] bg-[#171b25] px-2.5 py-1.5 text-xs text-zinc-300 hover:border-zinc-500 hover:text-white cursor-pointer lg:hidden"
                data-testid="mobile-history-btn"
              >
                <Clock className="h-3.5 w-3.5 text-cyan-400" />
                <span>{t.studio.historyShort}</span>
                <span className="rounded-full bg-[#242b3c] px-1.5 py-0.2 font-mono text-[10px] text-zinc-300">
                  {history.length}
                </span>
              </button>

              <button
                type="button"
                onClick={() => setMobileDrawer('params')}
                className="flex min-h-[36px] items-center gap-1.5 rounded-lg border border-[#282f3f] bg-[#171b25] px-2.5 py-1.5 text-xs text-zinc-300 hover:border-cyan-400/50 hover:text-white cursor-pointer lg:hidden"
                data-testid="mobile-params-btn"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
                <span>{t.studio.showParams}</span>
              </button>

              {/* Desktop Right Panel Toggle (>= lg) */}
              <button
                type="button"
                onClick={() => setParamsOpen((o) => !o)}
                className="hidden items-center gap-1.5 rounded-lg border border-[#282f3f] bg-[#171b25] px-2.5 py-1 text-xs text-zinc-300 hover:border-zinc-500 hover:text-white cursor-pointer lg:flex"
              >
                {paramsOpen ? (
                  <>
                    <PanelRightClose className="h-3.5 w-3.5 text-cyan-400" />
                    <span>{t.studio.hideParams}</span>
                  </>
                ) : (
                  <>
                    <PanelRightOpen className="h-3.5 w-3.5 text-cyan-400" />
                    <span>{t.studio.showParams}</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <div className="p-3 sm:p-3.5">
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                  e.preventDefault();
                  triggerSynthesize();
                }
              }}
              rows={6}
              placeholder={t.studio.placeholder}
              className="w-full resize-y rounded-lg border border-[#232836] bg-[#0d1016] p-3 sm:p-3.5 text-sm leading-relaxed text-zinc-100 placeholder-zinc-500 focus:border-indigo-400/60 focus:outline-none"
            />

            {/* Footer toolbar */}
            <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono text-[11px] text-zinc-400 tabular-nums">
                <span>
                  {text.length} {t.studio.chars}
                </span>
                <span className="text-zinc-600">·</span>
                <span>
                  {wordsCount} {t.studio.words}
                </span>
                <span className="text-zinc-600">·</span>
                <span>
                  {t.studio.estDuration} ~{estSeconds}s
                </span>
                <span className="hidden text-zinc-600 sm:inline">·</span>
                <span className="hidden text-zinc-500 sm:inline">{t.studio.shortcutHint}</span>
              </div>

              <div className="flex items-center gap-2">
                {capabilities.streaming && (
                  <label className="flex min-h-[42px] sm:min-h-0 cursor-pointer items-center gap-1.5 rounded-lg border border-[#262c3a] bg-[#0f1218] px-3 sm:px-2.5 py-1.5 text-xs text-zinc-300">
                    <input
                      type="checkbox"
                      checked={streamMode}
                      onChange={(e) => setStreamMode(e.target.checked)}
                      className="accent-cyan-400"
                    />
                    <Radio className="h-3.5 w-3.5 text-cyan-400" />
                    <span>{t.studio.streaming}</span>
                  </label>
                )}

                <button
                  type="button"
                  disabled={!text.trim() || synthesizing}
                  onClick={triggerSynthesize}
                  className="flex min-h-[42px] sm:min-h-0 flex-1 sm:flex-none items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 px-4 py-2 text-xs font-semibold text-[#0a0c10] shadow-lg shadow-indigo-500/20 transition-all hover:brightness-110 disabled:opacity-50 cursor-pointer"
                >
                  <Sparkles className={`h-3.5 w-3.5 ${synthesizing ? 'animate-spin' : ''}`} />
                  <span>{synthesizing ? t.studio.generating : t.studio.generate}</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Desktop Inline History Feed (>= lg) */}
        <div className="hidden flex-1 rounded-xl border border-[#242936] bg-[#13161d] lg:block">
          <div className="flex items-center justify-between border-b border-[#242936] px-4 py-2.5">
            <div className="flex items-center gap-2">
              <Clock className="h-4 w-4 text-cyan-400" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                {t.studio.historyTitle}
              </h2>
              <span className="rounded-full bg-[#1d2230] px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                {history.length}
              </span>
            </div>
            {history.length > 0 && (
              <button
                type="button"
                onClick={onClearHistory}
                className="text-xs text-zinc-500 hover:text-rose-400 cursor-pointer"
              >
                {t.studio.clearHistory}
              </button>
            )}
          </div>
          {historyBody}
        </div>
      </section>

      {/* Right Column (Desktop >= lg): Collapsible Synthesis Parameters */}
      {paramsOpen && (
        <aside className="order-3 hidden flex-col rounded-xl border border-[#242936] bg-[#13161d] lg:col-span-3 lg:flex">
          <div className="flex items-center justify-between border-b border-[#242936] px-3.5 py-3">
            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                {t.studio.paramsTitle}
              </h2>
            </div>
            <span className="font-mono text-[10px] uppercase text-indigo-300">{preset}</span>
          </div>
          {paramsBody}
        </aside>
      )}

      {/* Mobile / Tablet Modal Sheet Drawer (< lg) for Parameters & History */}
      {mobileDrawer !== 'none' && (
        <div
          className="fixed inset-0 z-50 flex items-end justify-center bg-black/70 backdrop-blur-xs sm:items-stretch sm:justify-end lg:hidden"
          onClick={() => setMobileDrawer('none')}
          role="dialog"
          aria-modal="true"
          data-testid="mobile-studio-drawer"
        >
          <div
            className="flex max-h-[86dvh] w-full flex-col overflow-hidden rounded-t-2xl border-t border-[#2a3142] bg-[#13161d] shadow-2xl sm:h-full sm:max-h-none sm:max-w-md sm:rounded-none sm:rounded-l-2xl sm:border-t-0 sm:border-l"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Mobile drag handle */}
            <div className="flex justify-center pt-2 sm:hidden">
              <span className="h-1 w-10 rounded-full bg-zinc-700" />
            </div>

            {/* Sheet Header */}
            <div className="flex items-center justify-between border-b border-[#242936] px-4 py-3">
              <div className="flex items-center gap-2">
                {mobileDrawer === 'params' ? (
                  <>
                    <SlidersHorizontal className="h-4 w-4 text-cyan-400" />
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
                      {t.studio.paramsTitle}
                    </h2>
                    <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] uppercase text-indigo-300">
                      {preset}
                    </span>
                  </>
                ) : (
                  <>
                    <Clock className="h-4 w-4 text-cyan-400" />
                    <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
                      {t.studio.historyTitle}
                    </h2>
                    <span className="rounded-full bg-[#1d2230] px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                      {history.length}
                    </span>
                  </>
                )}
              </div>

              <div className="flex items-center gap-2">
                {mobileDrawer === 'history' && history.length > 0 && (
                  <button
                    type="button"
                    onClick={onClearHistory}
                    className="rounded-md px-2 py-1 text-xs text-zinc-400 hover:text-rose-400 cursor-pointer"
                  >
                    {t.studio.clearHistory}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setMobileDrawer('none')}
                  className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#282f3f] bg-[#171b25] text-zinc-300 hover:text-white cursor-pointer"
                  aria-label="Close panel"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Sheet Body */}
            <div className="flex-1 overflow-y-auto">
              {mobileDrawer === 'params' ? paramsBody : historyBody}
            </div>

            {/* Sheet Footer */}
            <div className="border-t border-[#242936] bg-[#10131a] p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
              <button
                type="button"
                onClick={() => setMobileDrawer('none')}
                className="w-full min-h-[42px] rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 py-2 text-xs font-semibold text-[#0a0c10] hover:brightness-110 cursor-pointer"
              >
                {t.studio.closeSheet}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  suffix?: string;
  onChange: (value: number) => void;
}

const SliderControl: React.FC<SliderControlProps> = ({
  label,
  value,
  min,
  max,
  step,
  suffix = '',
  onChange,
}) => (
  <div>
    <div className="mb-1 flex items-center justify-between text-[11px]">
      <span className="text-zinc-400">{label}</span>
      <span className="font-mono text-zinc-200 tabular-nums">
        {Number.isInteger(step) ? value : value.toFixed(2)}
        {suffix}
      </span>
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

interface ToggleRowProps {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

const ToggleRow: React.FC<ToggleRowProps> = ({ label, checked, onChange }) => (
  <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[#232836] bg-[#0f1218] px-3 py-2 transition-colors hover:border-[#323a4f]">
    <span className="text-[11px] text-zinc-300">{label}</span>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={`relative h-4 w-8 rounded-full transition-colors cursor-pointer ${
        checked ? 'bg-cyan-400' : 'bg-zinc-700'
      }`}
    >
      <span
        className={`absolute top-0.5 h-3 w-3 rounded-full bg-[#0c0e12] transition-transform ${
          checked ? 'translate-x-4' : 'translate-x-0.5'
        }`}
      />
    </button>
  </label>
);
