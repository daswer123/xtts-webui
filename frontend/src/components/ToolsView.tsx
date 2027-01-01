import React, { useRef, useState } from 'react';
import {
  AudioLines,
  Languages,
  Play,
  Sparkles,
  Upload,
  Wand2,
} from 'lucide-react';
import type { AudioTrack, Capabilities, ToolJobResult, VoiceItem } from '../types/api';
import { LANGUAGES, RVC_MODELS } from '../api/mockData';
import { apiClient } from '../api/client';
import { useI18n } from '../i18n/useI18n';

interface ToolsViewProps {
  capabilities: Capabilities;
  voices: VoiceItem[];
  onPlayTrack: (track: AudioTrack) => void;
}

type ToolTab = 'v2v' | 'resemble' | 'translate';

export const ToolsView: React.FC<ToolsViewProps> = ({ capabilities, voices, onPlayTrack }) => {
  const { t } = useI18n();
  const [tab, setTab] = useState<ToolTab>('v2v');
  const [sourceFileName, setSourceFileName] = useState('studio_voice_take_01.wav');
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState<ToolJobResult | null>(null);

  // RVC / OpenVoice state
  const [v2vEngine, setV2vEngine] = useState<'rvc' | 'openvoice'>('rvc');
  const [rvcModel, setRvcModel] = useState(RVC_MODELS[0]);
  const [openVoiceRef, setOpenVoiceRef] = useState(voices[0]?.id ?? 'claribel');
  const [pitch, setPitch] = useState(0);
  const [indexRate, setIndexRate] = useState(0.65);
  const [f0Method, setF0Method] = useState('rmvpe');

  // Resemble Enhance state
  const [denoiseOnly, setDenoiseOnly] = useState(false);
  const [nfeSteps, setNfeSteps] = useState(64);
  const [tau, setTau] = useState(0.5);

  // Audio Translate state
  const [sourceLang, setSourceLang] = useState('en');
  const [targetLang, setTargetLang] = useState('ru');
  const [whisperModel, setWhisperModel] = useState('large-v3');
  const [preserveVoice, setPreserveVoice] = useState(true);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const runTool = async () => {
    setProcessing(true);
    try {
      let res: ToolJobResult;
      if (tab === 'v2v') {
        res = await apiClient.runTool(v2vEngine, {
          source_file: sourceFileName,
          model: rvcModel,
          ref_voice: voices.find((v) => v.id === openVoiceRef)?.name ?? openVoiceRef,
          pitch,
          index_rate: indexRate,
          f0_method: f0Method,
        });
      } else if (tab === 'resemble') {
        res = await apiClient.runTool('resemble', {
          source_file: sourceFileName,
          denoise_only: denoiseOnly,
          nfe_steps: nfeSteps,
          tau,
        });
      } else {
        res = await apiClient.runTool('translate', {
          source_file: sourceFileName,
          source_lang: sourceLang,
          target_lang: targetLang,
          whisper_model: whisperModel,
          preserve_voice: preserveVoice,
        });
      }
      setResult(res);
    } finally {
      setProcessing(false);
    }
  };

  const tabs: { id: ToolTab; label: string; icon: React.ReactNode; enabled: boolean }[] = [
    {
      id: 'v2v',
      label: t.tools.tabRvc,
      icon: <AudioLines className="h-4 w-4" />,
      enabled: capabilities.rvc || capabilities.openvoice,
    },
    {
      id: 'resemble',
      label: t.tools.tabResemble,
      icon: <Wand2 className="h-4 w-4" />,
      enabled: capabilities.resemble,
    },
    {
      id: 'translate',
      label: t.tools.tabTranslate,
      icon: <Languages className="h-4 w-4" />,
      enabled: capabilities.translate,
    },
  ];

  return (
    <div className="mx-auto max-w-[1300px] space-y-3.5 sm:space-y-4 p-3 sm:p-4">
      <div className="rounded-xl border border-[#242936] bg-[#13161d] p-3.5 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <h1 className="text-base font-semibold text-zinc-100">{t.tools.title}</h1>
            <p className="mt-0.5 text-xs text-zinc-400">{t.tools.subtitle}</p>
          </div>
          <div className="flex w-full sm:w-auto items-center gap-1 overflow-x-auto no-scrollbar rounded-lg border border-[#252b39] bg-[#0e1117] p-1">
            {tabs.map((item) => (
              <button
                key={item.id}
                type="button"
                disabled={!item.enabled}
                onClick={() => {
                  setTab(item.id);
                  setResult(null);
                }}
                className={`flex min-h-[38px] sm:min-h-0 shrink-0 whitespace-nowrap items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
                  tab === item.id
                    ? 'bg-indigo-500/20 text-cyan-200 ring-1 ring-indigo-400/35'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Input Audio + Settings */}
        <div className="space-y-4 rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-7">
          {/* Source audio box */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">
              {t.tools.sourceAudio}
            </label>
            <div
              onClick={() => fileInputRef.current?.click()}
              className="flex cursor-pointer flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-lg border border-dashed border-[#2c3345] bg-[#0f1218] px-3.5 sm:px-4 py-3 hover:border-cyan-400/50"
            >
              <div className="flex min-w-0 items-center gap-3">
                <Upload className="h-4 w-4 shrink-0 text-indigo-400" />
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-zinc-200">{sourceFileName}</p>
                  <p className="text-[11px] text-zinc-500">{t.tools.dropAudio}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setSourceFileName('demo_interview_clip.wav');
                }}
                className="min-h-[36px] sm:min-h-0 shrink-0 rounded-md border border-[#2a3142] bg-[#171c27] px-2.5 py-1 text-[11px] text-zinc-300 hover:text-white cursor-pointer"
              >
                {t.tools.useDemoSample}
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.flac,audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) setSourceFileName(f.name);
                }}
              />
            </div>
          </div>

          {/* Per-tool controls */}
          {tab === 'v2v' && (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={!capabilities.rvc}
                  onClick={() => setV2vEngine('rvc')}
                  className={`rounded-lg border py-2 font-medium cursor-pointer ${
                    v2vEngine === 'rvc'
                      ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                      : 'border-[#252b39] bg-[#0f1218] text-zinc-400'
                  }`}
                >
                  RVC v2
                </button>
                <button
                  type="button"
                  disabled={!capabilities.openvoice}
                  onClick={() => setV2vEngine('openvoice')}
                  className={`rounded-lg border py-2 font-medium cursor-pointer ${
                    v2vEngine === 'openvoice'
                      ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200'
                      : 'border-[#252b39] bg-[#0f1218] text-zinc-400'
                  }`}
                >
                  OpenVoice Tone Color
                </button>
              </div>

              {v2vEngine === 'rvc' ? (
                <>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-[11px] text-zinc-400">
                        {t.tools.rvcModel}
                      </label>
                      <select
                        value={rvcModel}
                        onChange={(e) => setRvcModel(e.target.value)}
                        className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                      >
                        {RVC_MODELS.map((m) => (
                          <option key={m} value={m}>
                            {m}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] text-zinc-400">
                        {t.tools.f0Method}
                      </label>
                      <select
                        value={f0Method}
                        onChange={(e) => setF0Method(e.target.value)}
                        className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                      >
                        <option value="rmvpe">rmvpe (Recommended)</option>
                        <option value="crepe">crepe</option>
                        <option value="harvest">harvest</option>
                      </select>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <div className="mb-1 flex justify-between text-[11px]">
                        <span className="text-zinc-400">{t.tools.pitchShift}</span>
                        <span className="font-mono text-zinc-200">{pitch} st</span>
                      </div>
                      <input
                        type="range"
                        min={-12}
                        max={12}
                        step={1}
                        value={pitch}
                        onChange={(e) => setPitch(Number(e.target.value))}
                        className="studio-slider w-full"
                      />
                    </div>
                    <div>
                      <div className="mb-1 flex justify-between text-[11px]">
                        <span className="text-zinc-400">{t.tools.indexRate}</span>
                        <span className="font-mono text-zinc-200">{indexRate.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={indexRate}
                        onChange={(e) => setIndexRate(Number(e.target.value))}
                        className="studio-slider w-full"
                      />
                    </div>
                  </div>
                </>
              ) : (
                <div>
                  <label className="mb-1 block text-[11px] text-zinc-400">{t.tools.refVoice}</label>
                  <select
                    value={openVoiceRef}
                    onChange={(e) => setOpenVoiceRef(e.target.value)}
                    className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                  >
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          )}

          {tab === 'resemble' && (
            <div className="space-y-3 text-xs">
              <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[#232836] bg-[#0f1218] px-3 py-2.5">
                <span className="text-zinc-300">{t.tools.denoiseOnly}</span>
                <input
                  type="checkbox"
                  checked={denoiseOnly}
                  onChange={(e) => setDenoiseOnly(e.target.checked)}
                  className="accent-cyan-400"
                />
              </label>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="text-zinc-400">{t.tools.nfeSteps}</span>
                    <span className="font-mono text-zinc-200">{nfeSteps}</span>
                  </div>
                  <input
                    type="range"
                    min={16}
                    max={128}
                    step={8}
                    value={nfeSteps}
                    onChange={(e) => setNfeSteps(Number(e.target.value))}
                    className="studio-slider w-full"
                  />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="text-zinc-400">{t.tools.tau}</span>
                    <span className="font-mono text-zinc-200">{tau.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={tau}
                    onChange={(e) => setTau(Number(e.target.value))}
                    className="studio-slider w-full"
                  />
                </div>
              </div>
            </div>
          )}

          {tab === 'translate' && (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <label className="mb-1 block text-[11px] text-zinc-400">
                    {t.tools.sourceLang}
                  </label>
                  <select
                    value={sourceLang}
                    onChange={(e) => setSourceLang(e.target.value)}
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
                    {t.tools.targetLang}
                  </label>
                  <select
                    value={targetLang}
                    onChange={(e) => setTargetLang(e.target.value)}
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
                    {t.tools.whisperModel}
                  </label>
                  <select
                    value={whisperModel}
                    onChange={(e) => setWhisperModel(e.target.value)}
                    className="w-full rounded-lg border border-[#262c3a] bg-[#0e1117] px-2.5 py-1.5 text-zinc-200"
                  >
                    <option value="large-v3">large-v3</option>
                    <option value="medium">medium</option>
                    <option value="small">small</option>
                  </select>
                </div>
              </div>
              <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[#232836] bg-[#0f1218] px-3 py-2.5">
                <span className="text-zinc-300">{t.tools.preserveVoice}</span>
                <input
                  type="checkbox"
                  checked={preserveVoice}
                  onChange={(e) => setPreserveVoice(e.target.checked)}
                  className="accent-cyan-400"
                />
              </label>
            </div>
          )}

          <button
            type="button"
            disabled={processing}
            onClick={runTool}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 py-2.5 text-xs font-semibold text-[#0a0c10] hover:brightness-110 disabled:opacity-50 cursor-pointer"
          >
            <Sparkles className={`h-4 w-4 ${processing ? 'animate-spin' : ''}`} />
            <span>{processing ? t.tools.processing : t.tools.runAction}</span>
          </button>
        </div>

        {/* Right: Result Preview */}
        <div className="flex flex-col justify-between rounded-xl border border-[#242936] bg-[#13161d] p-4 lg:col-span-5">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              {t.tools.resultTitle}
            </h2>
            {result ? (
              <div className="mt-4 space-y-3">
                <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/5 p-3.5">
                  <p className="text-sm font-medium text-cyan-200">{result.title}</p>
                  <p className="mt-1 font-mono text-[11px] text-zinc-400">
                    Duration: {result.duration_sec.toFixed(1)}s · 22.05 kHz WAV
                  </p>
                  <button
                    type="button"
                    onClick={() =>
                      onPlayTrack({
                        id: result.id,
                        title: result.title,
                        text: result.translated_text ?? result.title,
                        voice_id: result.tool,
                        voice_name: result.tool.toUpperCase(),
                        language: targetLang,
                        duration_sec: result.duration_sec,
                        audio_url: result.audio_url,
                        created_at: new Date().toISOString(),
                        elapsed_ms: 0,
                        preset: 'natural',
                        postprocess: { denoise: false, resemble: false, rvc: false },
                        peaks: result.peaks,
                      })
                    }
                    className="mt-3 flex items-center gap-2 rounded-lg bg-cyan-400/20 px-3 py-1.5 text-xs font-medium text-cyan-200 ring-1 ring-cyan-400/40 hover:bg-cyan-400/30 cursor-pointer"
                  >
                    <Play className="h-3.5 w-3.5 fill-current" />
                    <span>{t.tools.playInBar}</span>
                  </button>
                </div>

                {result.transcript && (
                  <div className="rounded-lg border border-[#232836] bg-[#0f1218] p-3">
                    <p className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      {t.tools.transcript}
                    </p>
                    <p className="mt-1 text-xs text-zinc-300">{result.transcript}</p>
                  </div>
                )}

                {result.translated_text && (
                  <div className="rounded-lg border border-[#232836] bg-[#0f1218] p-3">
                    <p className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                      {t.tools.translation}
                    </p>
                    <p className="mt-1 text-xs text-zinc-100">{result.translated_text}</p>
                  </div>
                )}
              </div>
            ) : (
              <div className="mt-12 text-center text-xs text-zinc-500">
                Configure parameters on the left and run the module to preview output here.
              </div>
            )}
          </div>

          <div className="mt-6 rounded-lg border border-[#222735] bg-[#0e1117] p-3 font-mono text-[11px] text-zinc-400 break-words">
            <span className="text-zinc-500">/api/v2/health capabilities: </span>
            rvc={String(capabilities.rvc)} · openvoice={String(capabilities.openvoice)} · resemble=
            {String(capabilities.resemble)} · translate={String(capabilities.translate)}
          </div>
        </div>
      </div>
    </div>
  );
};
