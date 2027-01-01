import React, { useEffect, useState } from 'react';
import type {
  AppMode,
  AudioTrack,
  HealthResponse,
  ModelItem,
  NavTab,
  PresetName,
  SynthesisParams,
  VoiceItem,
} from './types/api';
import { INITIAL_HEALTH, INITIAL_HISTORY, INITIAL_MODELS, INITIAL_VOICES } from './api/mockData';
import { apiClient } from './api/client';
import { Header } from './components/Header';
import { AudioPlayerBar } from './components/AudioPlayerBar';
import { StudioView } from './components/StudioView';
import { BatchView } from './components/BatchView';
import { ToolsView } from './components/ToolsView';
import { ModelsView } from './components/ModelsView';
import { FinetuneView } from './components/FinetuneView';

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse>(INITIAL_HEALTH);
  const [isMock, setIsMock] = useState(true);
  const [appMode, setAppMode] = useState<AppMode>('webui');
  const [activeTab, setActiveTab] = useState<NavTab>('studio');

  const [voices, setVoices] = useState<VoiceItem[]>(INITIAL_VOICES);
  const [history, setHistory] = useState<AudioTrack[]>(INITIAL_HISTORY);
  const [models, setModels] = useState<ModelItem[]>(INITIAL_MODELS);

  const [currentTrack, setCurrentTrack] = useState<AudioTrack | null>(INITIAL_HISTORY[0] ?? null);
  const [autoPlaySignal, setAutoPlaySignal] = useState(0);
  const [synthesizing, setSynthesizing] = useState(false);
  const [streamingTrack, setStreamingTrack] = useState(false);

  useEffect(() => {
    let active = true;
    (async () => {
      const res = await apiClient.getHealth();
      if (!active) return;
      setHealth(res.health);
      setIsMock(res.isMock);
      setAppMode(res.health.mode);
      if (res.health.mode === 'finetune') {
        setActiveTab('finetune');
      }
      const [v, h, m] = await Promise.all([
        apiClient.listVoices(),
        apiClient.listHistory(),
        apiClient.listModels(),
      ]);
      if (!active) return;
      setVoices(v);
      setHistory(h);
      setModels(m);
      if (h[0]) setCurrentTrack(h[0]);
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleSwitchMode = (mode: AppMode) => {
    setAppMode(mode);
    if (mode === 'finetune') {
      setActiveTab('finetune');
    } else if (activeTab === 'finetune') {
      setActiveTab('studio');
    }
  };

  const handleSelectTab = (tab: NavTab) => {
    setActiveTab(tab);
    if (tab !== 'finetune' && appMode === 'finetune') {
      setAppMode('webui');
    }
  };

  const handlePlayTrack = (track: AudioTrack, stream = false) => {
    setCurrentTrack(track);
    setStreamingTrack(stream);
    setAutoPlaySignal((n) => n + 1);
  };

  const handleSynthesize = async (
    params: SynthesisParams,
    preset: PresetName,
    stream: boolean,
  ) => {
    setSynthesizing(true);
    try {
      const track = await apiClient.synthesize(params, preset, stream);
      setHistory((prev) => [track, ...prev]);
      handlePlayTrack(track, stream);
    } finally {
      setSynthesizing(false);
    }
  };

  const handleUploadVoice = async (file: File, name?: string) => {
    const added = await apiClient.uploadVoice(file, name);
    setVoices((prev) => [added, ...prev]);
  };

  const handleDeleteVoice = async (voiceId: string) => {
    await apiClient.deleteVoice(voiceId);
    setVoices((prev) => prev.filter((v) => v.id !== voiceId));
  };

  const handleActivateModel = async (modelId: string) => {
    const updated = await apiClient.activateModel(modelId);
    setModels(updated);
    setHealth((prev) => ({ ...prev, active_model: modelId }));
  };

  const handleImportModelZip = async (file: File) => {
    const added = await apiClient.importModelZip(file);
    setModels((prev) => [added, ...prev]);
  };

  const handleDeleteModel = async (modelId: string) => {
    await apiClient.deleteModel(modelId);
    setModels((prev) => prev.filter((m) => m.id !== modelId));
  };

  const refreshModels = async () => {
    const list = await apiClient.listModels();
    setModels(list);
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#0c0e12] text-zinc-100">
      <Header
        health={health}
        isMock={isMock}
        appMode={appMode}
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onSwitchMode={handleSwitchMode}
      />

      <main className="flex-1 pb-8 md:pb-6">
        {activeTab === 'studio' && (
          <StudioView
            voices={voices}
            history={history}
            capabilities={health.capabilities}
            onSynthesize={handleSynthesize}
            onUploadVoice={handleUploadVoice}
            onDeleteVoice={handleDeleteVoice}
            onPlayTrack={(tr) => handlePlayTrack(tr, false)}
            onClearHistory={() => setHistory([])}
            synthesizing={synthesizing}
          />
        )}

        {activeTab === 'batch' && (
          <BatchView voices={voices} onPlayTrack={(tr) => handlePlayTrack(tr, false)} />
        )}

        {activeTab === 'tools' && (
          <ToolsView
            capabilities={health.capabilities}
            voices={voices}
            onPlayTrack={(tr) => handlePlayTrack(tr, false)}
          />
        )}

        {activeTab === 'models' && (
          <ModelsView
            models={models}
            onActivate={handleActivateModel}
            onImportZip={handleImportModelZip}
            onDeleteModel={handleDeleteModel}
          />
        )}

        {activeTab === 'finetune' && (
          <FinetuneView
            gpu={health.gpu}
            onPlayTrack={(tr) => handlePlayTrack(tr, false)}
            onModelExported={refreshModels}
          />
        )}
      </main>

      <AudioPlayerBar
        track={currentTrack}
        autoPlaySignal={autoPlaySignal}
        isStreaming={streamingTrack}
      />
    </div>
  );
};
