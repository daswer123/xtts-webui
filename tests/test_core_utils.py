"""Unit tests for CLI argument parsing, subtitle parsers, and voice2voice helpers."""

from __future__ import annotations

import os
from pathlib import Path

import app as webui_app
from server.subtitles import parse_ass, parse_batch_content, parse_srt, parse_txt


def test_cli_parser_and_env(monkeypatch):
    parser = webui_app.build_parser()
    args = parser.parse_args(
        [
            "-hs",
            "0.0.0.0",
            "-p",
            "8025",
            "-d",
            "cpu",
            "--vram-profile",
            "8gb",
            "--lowvram",
            "--rvc",
            "--resemble",
            "--translate",
            "--no-browser",
        ]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 8025
    assert args.device == "cpu"
    assert args.vram_profile == "8gb"
    assert args.lowvram is True
    assert args.deepspeed is False
    assert args.rvc is True
    assert args.resemble is True
    assert args.translate is True
    assert args.no_browser is True

    webui_app.apply_args_to_env(args)
    assert os.environ["DEVICE"] == "cpu"
    assert os.environ["BASE_URL"] == "http://0.0.0.0:8025"
    assert os.environ["DEEPSPEED"] == "false"
    assert os.environ["RVC_ENABLED"] == "true"
    assert os.environ["RESEMBLE_ENABLED"] == "true"
    assert os.environ["TRANSLATE_ENABLED"] == "true"

    cfg = webui_app.build_engine_config(args)
    assert cfg.device == "cpu"
    assert cfg.lowvram is True
    assert cfg.vram_profile == "8gb"


def test_subtitle_parsers_txt_srt_ass():
    txt_segs = parse_txt("Line one\n\n  Line two  \n")
    assert [s.text for s in txt_segs] == ["Line one", "Line two"]

    srt_raw = (
        "1\n"
        "00:00:01,000 --> 00:00:03,500\n"
        "Hello <i>world</i>!\n\n"
        "2\n"
        "00:00:04,000 --> 00:00:06,000\n"
        "Second subtitle line.\n"
    )
    srt_segs = parse_srt(srt_raw)
    assert len(srt_segs) == 2
    assert srt_segs[0].text == "Hello world!"
    assert srt_segs[0].start_ms == 1000
    assert srt_segs[0].end_ms == 3500

    ass_raw = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.50,0:00:02.25,Default,,0,0,0,,{\\i1}First\\Nline\n"
    )
    ass_segs = parse_ass(ass_raw)
    assert len(ass_segs) == 1
    assert ass_segs[0].text == "First line"
    assert ass_segs[0].start_ms == 500
    assert ass_segs[0].end_ms == 2250

    assert len(parse_batch_content(srt_raw, "srt")) == 2
    assert len(parse_batch_content(ass_raw, "ass")) == 1


def test_voice2voice_models_and_openvoice_case(tmp_path: Path):
    from scripts import voice2voice

    rvc_dir = tmp_path / "voice2voice" / "rvc"
    (rvc_dir / "base_models").mkdir(parents=True)
    (rvc_dir / "base_models" / "hubert.pth").write_bytes(b"x")
    (rvc_dir / "alice").mkdir(parents=True)
    (rvc_dir / "alice" / "alice.pth").write_bytes(b"model")

    models = voice2voice.get_rvc_models(tmp_path)
    assert len(models) == 1
    assert models[0]["model_name"] == "alice"
    assert "index_path" not in models[0]
    assert voice2voice.find_rvc_model_by_name(tmp_path, "alice") == (models[0]["model_path"], None)
    assert voice2voice.find_rvc_model_by_name(tmp_path, "missing") is None

    ov_dir = tmp_path / "voice2voice" / "openVoice"
    ov_dir.mkdir(parents=True)
    (ov_dir / "ref1.wav").write_bytes(b"wav")
    assert voice2voice.get_openvoice_refs(tmp_path) == ["ref1.wav"]
    assert voice2voice.find_openvoice_ref_by_name(tmp_path, "ref1.wav") == ov_dir / "ref1.wav"


def test_infer_rvc_omits_empty_index(monkeypatch):
    from scripts import voice2voice

    captured = []
    monkeypatch.setattr(voice2voice.subprocess, "run", lambda cmd, check=False: captured.append(cmd))
    monkeypatch.setenv("DEVICE", "cpu")

    ok = voice2voice.infer_rvc(
        pitch=0,
        index_rate=0.75,
        protect_voiceless=0.33,
        method="rmvpe",
        index_path="/tmp/alice.pth",
        model_path="",
        input_path="/tmp/in.wav",
        opt_path="/tmp/out.wav",
    )
    assert ok is True
    assert captured
    cmd = captured[0]
    assert "--model" in cmd and "/tmp/alice.pth" in cmd
    assert "--index" not in cmd
    assert "--device" in cmd and "cpu" in cmd
