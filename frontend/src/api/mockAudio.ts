/**
 * Generates a real playable WAV Blob URL (soft harmonic chime + formant-like cadence)
 * so the audio player and waveform work genuinely in Demo / Mock mode without external audio files.
 */
const urlCache = new Map<string, string>();

export function createDemoWavUrl(seed: string, durationSec = 3.2): string {
  const cacheKey = `${seed}:${durationSec.toFixed(1)}`;
  const cached = urlCache.get(cacheKey);
  if (cached) return cached;

  const sampleRate = 22050;
  const numSamples = Math.floor(sampleRate * durationSec);
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let hash = 0;
  for (let i = 0; i < seed.length; i++) {
    hash = (hash * 31 + seed.charCodeAt(i)) >>> 0;
  }
  const baseFreq = 165 + (hash % 130);

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const progress = t / durationSec;
    const fadeIn = Math.min(1, t / 0.08);
    const fadeOut = Math.min(1, (durationSec - t) / 0.14);
    const syllableEnv = 0.55 + 0.45 * Math.sin(t * 7.5 + (hash % 5)) * Math.cos(t * 2.3);
    const pitchMod = 1 + 0.04 * Math.sin(t * 4.2 + progress * 3);
    const f = baseFreq * pitchMod;
    const sample =
      (Math.sin(2 * Math.PI * f * t) * 0.55 +
        Math.sin(2 * Math.PI * f * 2 * t) * 0.25 +
        Math.sin(2 * Math.PI * f * 3 * t) * 0.12) *
      fadeIn *
      fadeOut *
      Math.max(0.15, syllableEnv) *
      0.26;
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(44 + i * 2, Math.floor(clamped * 32767), true);
  }

  const blob = new Blob([buffer], { type: 'audio/wav' });
  const url = URL.createObjectURL(blob);
  urlCache.set(cacheKey, url);
  return url;
}

export function generateDeterministicPeaks(seed: string, count = 72): number[] {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const peaks: number[] = [];
  for (let i = 0; i < count; i++) {
    h ^= h << 13;
    h ^= h >>> 17;
    h ^= h << 5;
    const raw = ((h >>> 0) % 1000) / 1000;
    const envelope = Math.sin((i / (count - 1)) * Math.PI);
    const val = Math.max(0.1, Math.min(0.98, (0.18 + raw * 0.78) * (0.45 + 0.55 * envelope)));
    peaks.push(Number(val.toFixed(3)));
  }
  return peaks;
}
