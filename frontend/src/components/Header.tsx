import React from 'react';
import {
  Activity,
  AudioWaveform,
  Boxes,
  Cpu,
  FileAudio2,
  FlaskConical,
  Languages,
  Sliders,
  Sparkles,
} from 'lucide-react';
import type { AppMode, HealthResponse, NavTab } from '../types/api';
import { useI18n } from '../i18n/useI18n';

interface HeaderProps {
  health: HealthResponse;
  isMock: boolean;
  appMode: AppMode;
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  onSwitchMode: (mode: AppMode) => void;
}

export const Header: React.FC<HeaderProps> = ({
  health,
  isMock,
  appMode,
  activeTab,
  onSelectTab,
  onSwitchMode,
}) => {
  const { locale, setLocale, t } = useI18n();
  const caps = health.capabilities;

  const navItems: { id: NavTab; label: string; icon: React.ReactNode; visible: boolean }[] = [
    {
      id: 'studio',
      label: t.nav.studio,
      icon: <AudioWaveform className="w-4 h-4" />,
      visible: appMode === 'webui' && caps.tts,
    },
    {
      id: 'batch',
      label: t.nav.batch,
      icon: <FileAudio2 className="w-4 h-4" />,
      visible: appMode === 'webui' && caps.batch,
    },
    {
      id: 'tools',
      label: t.nav.tools,
      icon: <Sliders className="w-4 h-4" />,
      visible:
        appMode === 'webui' && (caps.rvc || caps.openvoice || caps.resemble || caps.translate),
    },
    {
      id: 'models',
      label: t.nav.models,
      icon: <Boxes className="w-4 h-4" />,
      visible: appMode === 'webui',
    },
    {
      id: 'finetune',
      label: t.nav.finetune,
      icon: <FlaskConical className="w-4 h-4" />,
      visible: caps.finetune,
    },
  ];

  const vramPct = health.gpu.vram_total_gb
    ? Math.min(100, Math.round((health.gpu.vram_used_gb / health.gpu.vram_total_gb) * 100))
    : 0;

  const visibleNavItems = navItems.filter((item) => item.visible);

  return (
    <header className="sticky top-0 z-30 border-b border-[#242936] bg-[#0f1218]/95 backdrop-blur-md">
      <div className="mx-auto flex h-13 sm:h-14 max-w-[1600px] items-center justify-between gap-2 sm:gap-3 px-3 sm:px-4">
        {/* Brand */}
        <div className="flex min-w-0 shrink-0 items-center gap-2 sm:gap-3">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500/25 to-cyan-400/20 ring-1 ring-cyan-400/30">
            <Sparkles className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5 sm:gap-2">
              <span className="whitespace-nowrap text-sm font-semibold tracking-tight text-zinc-100">
                {t.app.title}
              </span>
              <span className="hidden rounded bg-zinc-800/90 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 sm:inline">
                v{health.version}
              </span>
            </div>
            <p className="hidden text-[11px] text-zinc-500 xl:block">{t.app.subtitle}</p>
          </div>
        </div>

        {/* Center Navigation (Desktop >= lg) */}
        <nav className="hidden items-center gap-1 overflow-x-auto py-1 lg:flex" aria-label="Primary">
          {visibleNavItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-indigo-500/15 text-cyan-200 ring-1 ring-indigo-400/35'
                    : 'text-zinc-400 hover:bg-[#1a1f2b] hover:text-zinc-200'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right Status & Controls */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          {/* App Mode Switcher (webui | finetune) */}
          {caps.finetune && (
            <div className="flex items-center rounded-lg border border-[#242936] bg-[#13161d] p-0.5">
              <button
                type="button"
                onClick={() => onSwitchMode('webui')}
                className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  appMode === 'webui'
                    ? 'bg-indigo-500/25 text-indigo-200'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {t.app.modeWebui}
              </button>
              <button
                type="button"
                onClick={() => onSwitchMode('finetune')}
                className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  appMode === 'finetune'
                    ? 'bg-cyan-500/25 text-cyan-200'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {t.app.modeFinetune}
              </button>
            </div>
          )}

          {/* GPU / VRAM Badge */}
          <div
            className="hidden items-center gap-2 rounded-lg border border-[#242936] bg-[#13161d] px-2.5 py-1 text-[11px] md:flex"
            title={`${health.gpu.name} · CUDA ${health.gpu.cuda_version ?? 'N/A'}`}
          >
            <Cpu className="h-3.5 w-3.5 text-emerald-400" />
            {health.gpu.available ? (
              <div className="flex items-center gap-1.5 font-mono text-zinc-300 tabular-nums">
                <span className="max-w-[110px] truncate text-zinc-400">
                  {health.gpu.name.replace('NVIDIA ', '')}
                </span>
                <span className="text-zinc-600">|</span>
                <span className="text-cyan-300">
                  {health.gpu.vram_used_gb.toFixed(1)}/{health.gpu.vram_total_gb.toFixed(0)}G
                </span>
                <span className="h-1.5 w-10 overflow-hidden rounded-full bg-zinc-800">
                  <span
                    className="block h-full rounded-full bg-gradient-to-r from-indigo-400 to-cyan-400"
                    style={{ width: `${vramPct}%` }}
                  />
                </span>
              </div>
            ) : (
              <span className="font-mono text-zinc-400">{t.app.noGpu}</span>
            )}
          </div>

          {/* Connection / Mock Badge */}
          <div
            className={`flex h-8 sm:h-auto items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-medium ${
              isMock
                ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
            }`}
            title={isMock ? t.app.demoBadge : t.app.liveBadge}
          >
            <Activity className="h-3.5 w-3.5 sm:h-3 sm:w-3" />
            <span className="hidden sm:inline">
              {isMock ? t.app.demoBadge : t.app.liveBadge}
            </span>
          </div>

          {/* Locale Toggle */}
          <button
            type="button"
            onClick={() => setLocale(locale === 'en' ? 'ru' : 'en')}
            className="flex h-8 sm:h-auto items-center gap-1 rounded-lg border border-[#242936] bg-[#13161d] px-2 py-1 text-[11px] font-mono font-medium text-zinc-300 transition-colors hover:border-zinc-600 hover:text-white cursor-pointer"
            title="Switch language EN / RU"
          >
            <Languages className="h-3.5 w-3.5 text-indigo-400" />
            <span>{locale.toUpperCase()}</span>
          </button>
        </div>
      </div>

      {/* Mobile & Tablet Horizontal Scrollable Nav (< lg) */}
      <nav
        className="flex items-center gap-1.5 overflow-x-auto no-scrollbar border-t border-[#1e2330] px-3 py-1.5 lg:hidden"
        aria-label="Mobile Primary"
      >
        {visibleNavItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex min-h-[40px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-xs font-medium transition-colors cursor-pointer ${
                active
                  ? 'bg-indigo-500/15 text-cyan-200 ring-1 ring-indigo-400/35'
                  : 'text-zinc-400 hover:bg-[#1a1f2b] hover:text-zinc-200'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>
    </header>
  );
};
