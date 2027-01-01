import importlib
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _ensure_stub_deps(monkeypatch):
    """Stub optional heavy/third-party deps so core utilities can be tested without GPU stack."""
    if "loguru" not in sys.modules:
        fake_loguru = types.ModuleType("loguru")
        fake_loguru.logger = MagicMock()
        monkeypatch.setitem(sys.modules, "loguru", fake_loguru)
    if "requests" not in sys.modules:
        monkeypatch.setitem(sys.modules, "requests", MagicMock())
    if "tqdm" not in sys.modules:
        fake_tqdm = types.ModuleType("tqdm")
        fake_tqdm.tqdm = MagicMock()
        monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    if "packaging" not in sys.modules:
        fake_pkg = types.ModuleType("packaging")
        fake_pkg.version = MagicMock()
        monkeypatch.setitem(sys.modules, "packaging", fake_pkg)


def test_cli_parser_and_env(monkeypatch):
    _ensure_stub_deps(monkeypatch)
    sys.modules.pop("app", None)
    app = importlib.import_module("app")

    parser = app.build_parser()
    args = parser.parse_args(["-hs", "0.0.0.0", "-p", "8025", "-d", "cpu", "--lowvram", "--rvc", "--no-browser"])
    assert args.host == "0.0.0.0"
    assert args.port == 8025
    assert args.device == "cpu"
    assert args.lowvram is True
    assert args.deepspeed is False
    assert args.rvc is True
    assert args.no_browser is True

    app.apply_args_to_env(args)
    assert os.environ["DEVICE"] == "cpu"
    assert os.environ["BASE_URL"] == "http://0.0.0.0:8025"
    assert os.environ["DEEPSPEED"] == "false"
    assert os.environ["RVC_ENABLED"] == "true"


def test_i18n_loads_tools_key_and_fallbacks(monkeypatch):
    from i18n.i18n import I18nAuto

    monkeypatch.setenv("LANGUAGE", "en_US")
    en = I18nAuto()
    assert en.language == "en_US"
    assert en("Tools") == "Tools"

    monkeypatch.setenv("LANGUAGE", "ru_RU")
    ru = I18nAuto()
    assert ru.language == "ru_RU"
    assert ru("Tools") == "Инструменты"

    monkeypatch.setenv("LANGUAGE", "nonexistent_XX")
    fallback = I18nAuto()
    assert fallback.language == "en_US"


def test_voice2voice_models_and_openvoice_case(tmp_path, monkeypatch):
    from scripts import voice2voice

    # RVC model discovery (single model works, base_models excluded)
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

    # OpenVoice discovery works with capitalized repo folder `openVoice`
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


def test_modeldownloader_creates_missing_models_dir(tmp_path, monkeypatch):
    _ensure_stub_deps(monkeypatch)
    sys.modules.pop("scripts.modeldownloader", None)
    md = importlib.import_module("scripts.modeldownloader")

    models_dir = tmp_path / "models"
    assert not models_dir.exists()
    folders = md.get_folder_names_advanced(models_dir)
    assert models_dir.is_dir()
    assert folders == ["v2.0.3", "v2.0.2", "main"]
