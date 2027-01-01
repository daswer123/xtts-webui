import React, { useRef, useState } from 'react';
import { Boxes, CheckCircle2, HardDrive, Loader2, Trash2, Upload } from 'lucide-react';
import type { ModelItem } from '../types/api';
import { useI18n } from '../i18n/useI18n';

interface ModelsViewProps {
  models: ModelItem[];
  onActivate: (modelId: string) => Promise<void>;
  onImportZip: (file: File) => Promise<void>;
  onDeleteModel: (modelId: string) => Promise<void>;
}

export const ModelsView: React.FC<ModelsViewProps> = ({
  models,
  onActivate,
  onImportZip,
  onDeleteModel,
}) => {
  const { t } = useI18n();
  const [switchingId, setSwitchingId] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleActivate = async (id: string) => {
    setSwitchingId(id);
    try {
      await onActivate(id);
    } finally {
      setSwitchingId(null);
    }
  };

  const handleZipSelect = async (files: FileList | null) => {
    const f = files?.[0];
    if (!f) return;
    setImporting(true);
    try {
      await onImportZip(f);
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1300px] space-y-3.5 sm:space-y-4 p-3 sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 sm:gap-4 rounded-xl border border-[#242936] bg-[#13161d] p-3.5 sm:p-4">
        <div className="min-w-0">
          <h1 className="text-base font-semibold text-zinc-100">{t.models.title}</h1>
          <p className="mt-0.5 text-xs text-zinc-400">{t.models.subtitle}</p>
        </div>

        <div className="w-full sm:w-auto">
          <button
            type="button"
            disabled={importing}
            onClick={() => fileInputRef.current?.click()}
            className="flex min-h-[40px] sm:min-h-0 w-full sm:w-auto items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-indigo-500 to-cyan-500 px-4 py-2 text-xs font-semibold text-[#0a0c10] hover:brightness-110 disabled:opacity-50 cursor-pointer"
          >
            {importing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Upload className="h-3.5 w-3.5" />
            )}
            <span>{importing ? t.models.importing : t.models.importZip}</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".zip"
            className="hidden"
            onChange={(e) => handleZipSelect(e.target.files)}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {models.map((model) => {
          const isSwitching = switchingId === model.id;
          return (
            <div
              key={model.id}
              className={`flex flex-col justify-between rounded-xl border p-4 transition-all ${
                model.active
                  ? 'border-cyan-400/60 bg-[#151a25] ring-1 ring-cyan-400/20'
                  : 'border-[#242936] bg-[#13161d] hover:border-[#323a4f]'
              }`}
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <div
                      className={`flex h-8 w-8 items-center justify-center rounded-lg ${
                        model.active
                          ? 'bg-cyan-500/15 text-cyan-300'
                          : 'bg-[#1c212e] text-indigo-300'
                      }`}
                    >
                      <Boxes className="h-4 w-4" />
                    </div>
                    <div>
                      <h2 className="text-sm font-semibold text-zinc-100">{model.name}</h2>
                      <div className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                        <span
                          className={`rounded px-1.5 py-0.5 uppercase ${
                            model.kind === 'base'
                              ? 'bg-indigo-500/15 text-indigo-300'
                              : 'bg-emerald-500/15 text-emerald-300'
                          }`}
                        >
                          {model.kind === 'base' ? t.models.base : t.models.finetuned}
                        </span>
                        <span>{model.version}</span>
                      </div>
                    </div>
                  </div>

                  {model.active && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
                      <CheckCircle2 className="h-3 w-3" />
                      {t.models.active}
                    </span>
                  )}
                </div>

                <p className="mt-3 text-xs leading-relaxed text-zinc-400">{model.description}</p>

                <div className="mt-3 flex flex-wrap items-center gap-2 font-mono text-[11px] text-zinc-400">
                  <span className="inline-flex items-center gap-1 rounded bg-[#0e1117] px-2 py-0.5">
                    <HardDrive className="h-3 w-3 text-zinc-500" />
                    {model.size_gb.toFixed(2)} GB
                  </span>
                  <span className="rounded bg-[#0e1117] px-2 py-0.5">
                    {model.languages.length} {t.models.languages.toLowerCase()}
                  </span>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between gap-2 border-t border-[#222735] pt-3">
                {model.active ? (
                  <span className="text-xs font-medium text-cyan-300">Loaded in VRAM</span>
                ) : (
                  <button
                    type="button"
                    disabled={isSwitching}
                    onClick={() => handleActivate(model.id)}
                    className="flex min-h-[38px] sm:min-h-0 items-center gap-1.5 rounded-lg border border-indigo-400/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25 cursor-pointer"
                  >
                    {isSwitching && <Loader2 className="h-3 w-3 animate-spin" />}
                    <span>{isSwitching ? t.models.activating : t.models.activate}</span>
                  </button>
                )}

                {model.kind === 'finetuned' && !model.active && (
                  <button
                    type="button"
                    onClick={() => onDeleteModel(model.id)}
                    className="rounded-md p-1.5 text-zinc-500 hover:bg-rose-500/10 hover:text-rose-400 cursor-pointer"
                    title={t.models.delete}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
