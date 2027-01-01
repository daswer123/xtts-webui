import React, { useEffect, useRef, useState } from 'react';
import { Download, Pause, Play, Radio, Volume2, VolumeX } from 'lucide-react';
import type { AudioTrack } from '../types/api';
import { useI18n } from '../i18n/useI18n';

interface AudioPlayerBarProps {
  track: AudioTrack | null;
  autoPlaySignal: number;
  isStreaming?: boolean;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export const AudioPlayerBar: React.FC<AudioPlayerBarProps> = ({
  track,
  autoPlaySignal,
  isStreaming = false,
}) => {
  const { t } = useI18n();
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [muted, setMuted] = useState(false);
  const [volume, setVolume] = useState(0.9);
  const [rate, setRate] = useState(1);

  useEffect(() => {
    const el = audioRef.current;
    if (!el || !track) return;
    el.src = track.audio_url;
    el.playbackRate = rate;
    el.volume = muted ? 0 : volume;
    setCurrentTime(0);
    setDuration(track.duration_sec);
    if (autoPlaySignal > 0) {
      el.play()
        .then(() => setPlaying(true))
        .catch(() => setPlaying(false));
    } else {
      setPlaying(false);
    }
  }, [track, autoPlaySignal]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    el.volume = muted ? 0 : volume;
    el.playbackRate = rate;
  }, [muted, volume, rate]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el || !track) return;
    if (playing) {
      el.pause();
      setPlaying(false);
    } else {
      el.play()
        .then(() => setPlaying(true))
        .catch(() => setPlaying(false));
    }
  };

  const handleSeek = (ratio: number) => {
    const el = audioRef.current;
    if (!el || !track) return;
    const total = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : duration;
    const target = Math.max(0, Math.min(total, ratio * total));
    el.currentTime = target;
    setCurrentTime(target);
  };

  const totalDur = duration || track?.duration_sec || 0;
  const progress = totalDur > 0 ? Math.min(1, currentTime / totalDur) : 0;
  const peaks = track?.peaks?.length ? track.peaks : Array.from({ length: 64 }, () => 0.16);

  return (
    <footer className="sticky bottom-0 z-30 border-t border-[#242936] bg-[#10131a]/95 backdrop-blur-md pb-[env(safe-area-inset-bottom)]">
      <audio
        ref={audioRef}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
            setDuration(e.currentTarget.duration);
          }
        }}
        onEnded={() => setPlaying(false)}
      />

      <div className="mx-auto flex max-w-[1600px] flex-col gap-2 px-3 py-2 md:flex-row md:items-center md:gap-4 md:px-4 md:py-2.5">
        {/* Row 1 on mobile / Left group on desktop: Play + Track info + Mobile compact actions */}
        <div className="flex items-center gap-3 md:contents">
          {/* Play button */}
          <button
            type="button"
            disabled={!track}
            onClick={togglePlay}
            className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-full transition-all cursor-pointer ${
              track
                ? 'bg-gradient-to-tr from-indigo-500 to-cyan-400 text-[#0b0d12] shadow-lg shadow-cyan-500/20 hover:brightness-110'
                : 'bg-[#1a1f2b] text-zinc-600 cursor-not-allowed'
            }`}
            aria-label={playing ? 'Pause' : 'Play'}
          >
            {playing ? (
              <Pause className="h-4 w-4 fill-current" />
            ) : (
              <Play className="h-4 w-4 translate-x-0.5 fill-current" />
            )}
          </button>

          {/* Track info */}
          <div className="min-w-0 flex-1 md:w-56 md:flex-none md:shrink-0">
            {track ? (
              <>
                <div className="flex items-center gap-1.5">
                  <p className="truncate text-xs font-medium text-zinc-100">{track.title}</p>
                  {isStreaming && (
                    <span className="inline-flex shrink-0 items-center gap-1 rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[9px] text-cyan-300">
                      <Radio className="h-2.5 w-2.5 animate-pulse" />
                      {t.player.liveStream}
                    </span>
                  )}
                </div>
                <p className="truncate text-[11px] text-zinc-400">
                  {track.voice_name} · <span className="font-mono uppercase">{track.language}</span>
                </p>
              </>
            ) : (
              <p className="truncate text-xs text-zinc-500">{t.player.noTrack}</p>
            )}
          </div>

          {/* Mobile quick actions (speed + download) */}
          <div className="flex shrink-0 items-center gap-1.5 md:hidden">
            <button
              type="button"
              onClick={() => setRate((r) => (r >= 1.5 ? 0.75 : Number((r + 0.25).toFixed(2))))}
              className="flex h-9 items-center rounded-lg border border-[#242936] bg-[#141821] px-2 font-mono text-[11px] text-zinc-300 hover:border-zinc-600 cursor-pointer tabular-nums"
              title={t.player.speed}
            >
              {rate}x
            </button>
            {track && (
              <a
                href={track.audio_url}
                download={`${track.id}.wav`}
                className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#2a3142] bg-[#161b26] text-zinc-200 transition-colors hover:border-cyan-400/50 hover:text-cyan-200"
                aria-label={t.player.download}
                title={t.player.download}
              >
                <Download className="h-4 w-4" />
              </a>
            )}
          </div>
        </div>

        {/* Row 2 on mobile / Center on desktop: Interactive Waveform */}
        <div className="flex flex-1 items-center gap-2 sm:gap-3 min-w-0">
          <span className="font-mono text-[11px] text-zinc-400 tabular-nums w-8 sm:w-9 text-right shrink-0">
            {formatTime(currentTime)}
          </span>
          <div
            className="group relative flex h-8 md:h-10 flex-1 items-center gap-[1.5px] sm:gap-[2px] rounded-lg bg-[#141821] px-2 cursor-pointer ring-1 ring-[#232836] touch-none"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              handleSeek((e.clientX - rect.left) / rect.width);
            }}
            role="slider"
            aria-label="Audio waveform seek"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
          >
            {peaks.map((pk, idx) => {
              const barRatio = idx / peaks.length;
              const active = barRatio <= progress;
              return (
                <div
                  key={idx}
                  className={`flex-1 rounded-full transition-colors ${
                    active
                      ? 'bg-gradient-to-t from-indigo-400 to-cyan-300'
                      : 'bg-zinc-700/70 group-hover:bg-zinc-600'
                  }`}
                  style={{ height: `${Math.max(14, Math.round(pk * 88))}%` }}
                />
              );
            })}
          </div>
          <span className="font-mono text-[11px] text-zinc-500 tabular-nums w-8 sm:w-9 shrink-0">
            {formatTime(totalDur)}
          </span>
        </div>

        {/* Desktop Speed, Volume & Download */}
        <div className="hidden items-center gap-2.5 md:flex">
          <button
            type="button"
            onClick={() => setRate((r) => (r >= 1.5 ? 0.75 : Number((r + 0.25).toFixed(2))))}
            className="rounded-md border border-[#242936] bg-[#141821] px-2 py-1 font-mono text-[11px] text-zinc-300 hover:border-zinc-600 cursor-pointer tabular-nums"
            title={t.player.speed}
          >
            {rate}x
          </button>

          <button
            type="button"
            onClick={() => setMuted((m) => !m)}
            className="text-zinc-400 hover:text-zinc-200 cursor-pointer"
            aria-label="Toggle mute"
          >
            {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={muted ? 0 : volume}
            onChange={(e) => {
              setMuted(false);
              setVolume(Number(e.target.value));
            }}
            className="studio-slider w-16"
            aria-label="Volume"
          />

          {track && (
            <a
              href={track.audio_url}
              download={`${track.id}.wav`}
              className="flex items-center gap-1.5 rounded-lg border border-[#2a3142] bg-[#161b26] px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:border-cyan-400/50 hover:text-cyan-200"
            >
              <Download className="h-3.5 w-3.5" />
              <span>{t.player.download}</span>
            </a>
          )}
        </div>
      </div>
    </footer>
  );
};
