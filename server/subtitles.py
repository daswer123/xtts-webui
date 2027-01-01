"""Parsers for .txt / .srt / .ass batch inputs, subtitle timing sync, and ZIP packaging."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import zipfile

from pydub import AudioSegment

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_ASS_TIME_RE = re.compile(r"(\d+):(\d{2}):(\d{2})\.(\d{1,2})")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SubtitleSegment:
    """Single text segment with optional start/end timestamps in milliseconds."""

    text: str
    start_ms: int | None = None
    end_ms: int | None = None


def _hms_to_ms(h: str, m: str, s: str, ms: str) -> int:
    ms_val = int(ms.ljust(3, "0")[:3])
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + ms_val


def _ass_time_to_ms(raw: str) -> int:
    match = _ASS_TIME_RE.search(raw.strip())
    if not match:
        return 0
    h, m, s, cs = match.groups()
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + int(cs.ljust(2, "0")[:2]) * 10


def parse_txt(content: str) -> list[SubtitleSegment]:
    """Split plain text into non-empty lines/paragraphs."""
    segments: list[SubtitleSegment] = []
    for raw_line in content.splitlines():
        cleaned = raw_line.strip()
        if cleaned:
            segments.append(SubtitleSegment(text=cleaned))
    return segments


def parse_srt(content: str) -> list[SubtitleSegment]:
    """Parse SubRip (.srt) subtitle content into timed segments."""
    segments: list[SubtitleSegment] = []
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        time_line_idx = -1
        match = None
        for idx, line in enumerate(lines):
            m = _SRT_TIME_RE.search(line)
            if m:
                time_line_idx = idx
                match = m
                break
        if match is None:
            continue
        start_ms = _hms_to_ms(*match.groups()[:4])
        end_ms = _hms_to_ms(*match.groups()[4:])
        text_lines = lines[time_line_idx + 1 :]
        text = _HTML_TAG_RE.sub("", " ".join(text_lines)).strip()
        if text:
            segments.append(SubtitleSegment(text=text, start_ms=start_ms, end_ms=end_ms))
    return segments


def parse_ass(content: str) -> list[SubtitleSegment]:
    """Parse Advanced SubStation Alpha (.ass / .ssa) dialogue lines."""
    segments: list[SubtitleSegment] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line.startswith("Dialogue:"):
            continue
        payload = line[len("Dialogue:") :].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        start_ms = _ass_time_to_ms(parts[1])
        end_ms = _ass_time_to_ms(parts[2])
        raw_text = parts[9].replace("\\N", " ").replace("\\n", " ")
        cleaned = _ASS_TAG_RE.sub("", raw_text).strip()
        if cleaned:
            segments.append(SubtitleSegment(text=cleaned, start_ms=start_ms, end_ms=end_ms))
    return segments


def parse_batch_content(content: str, fmt: str) -> list[SubtitleSegment]:
    """Dispatch parser by format ('txt', 'srt', 'ass')."""
    normalized = fmt.lower().lstrip(".")
    if normalized == "srt":
        parsed = parse_srt(content)
        return parsed if parsed else parse_txt(content)
    if normalized == "ass":
        parsed = parse_ass(content)
        return parsed if parsed else parse_txt(content)
    return parse_txt(content)


def merge_segments_audio(
    segment_wavs: list[tuple[SubtitleSegment, Path]],
    output_path: Path,
    *,
    sync_subtitles: bool = False,
    pause_ms: int = 180,
) -> float:
    """Concatenate synthesized segment WAVs, optionally aligning to subtitle timestamps.

    Returns total duration in seconds.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = AudioSegment.empty()

    for idx, (seg, wav_path) in enumerate(segment_wavs):
        clip = AudioSegment.from_wav(str(wav_path))
        if sync_subtitles and seg.start_ms is not None:
            current_ms = len(combined)
            if seg.start_ms > current_ms:
                combined += AudioSegment.silent(duration=seg.start_ms - current_ms)
            if seg.end_ms is not None and seg.end_ms > seg.start_ms:
                target_ms = seg.end_ms - seg.start_ms
                if len(clip) > target_ms and target_ms > 200:
                    ratio = min(1.5, len(clip) / float(target_ms))
                    # Lightweight playback-rate adjustment via frame_rate resampling
                    sped = clip._spawn(
                        clip.raw_data,
                        overrides={"frame_rate": int(clip.frame_rate * ratio)},
                    ).set_frame_rate(clip.frame_rate)
                    clip = sped
            combined += clip
        else:
            if idx > 0 and pause_ms > 0:
                combined += AudioSegment.silent(duration=pause_ms)
            combined += clip

    combined.export(str(output_path), format="wav")
    return round(len(combined) / 1000.0, 2)


def build_batch_zip(wav_paths: list[Path], zip_path: Path) -> Path:
    """Package synthesized batch WAV files into a single ZIP archive."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in wav_paths:
            if path.is_file():
                archive.write(path, arcname=path.name)
    return zip_path
