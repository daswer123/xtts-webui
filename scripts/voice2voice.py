import subprocess
import sys
import os
import glob
from pathlib import Path
import shutil


def _get_rvc_python(base_dir=None):
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    if sys.platform == "win32":
        candidate = root / "venv" / "rvc_venv" / "Scripts" / "python.exe"
    else:
        candidate = root / "venv" / "rvc_venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def _get_v2v_device():
    requested = os.getenv("DEVICE", "cuda").strip().lower()
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
    except Exception:
        pass
    return "cuda:0" if requested == "cuda" else requested


def _get_openvoice_dir(this_dir):
    base = Path(this_dir) / "voice2voice"
    for name in ("openvoice", "openVoice"):
        candidate = base / name
        if candidate.is_dir():
            return candidate
    fallback = base / "openvoice"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_rvc_models(this_dir):
    rvc_models_base = Path(this_dir) / "voice2voice" / "rvc"
    if not rvc_models_base.is_dir():
        return []

    # exclude the base_models folder from scanning
    exclude_dir = rvc_models_base / "base_models"

    models = []

    # Go through all folders inside rvc except base_models
    for model_dir in sorted(rvc_models_base.iterdir()):
        if model_dir.is_dir() and model_dir != exclude_dir:
            pth_files = sorted(model_dir.glob('*.pth'))
            index_files = sorted(model_dir.glob('*.index'))
            model_name = model_dir.name

            # If there are .pth files, add model information to the list
            if pth_files:
                model_info = {'model_name': model_name}
                model_info['model_path'] = str(pth_files[0].absolute())
                if index_files:
                    model_info['index_path'] = str(index_files[0].absolute())
                models.append(model_info)

    return models


def find_rvc_model_by_name(this_dir, model_name):
    models = get_rvc_models(this_dir)
    for model in models:
        if model['model_name'] == model_name:
            # Check model_index key if it's exists
            model_index = model.get('index_path', None)
            return model["model_path"], model_index
    return None


def get_openvoice_refs(this_dir):
    openvoice_models_base = _get_openvoice_dir(this_dir)

    # Define a list of audio file extensions you are interested in
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".aac"}

    audio_files = []

    # Iterate through the openvoice_models_base directory recursively
    for audio_file in sorted(openvoice_models_base.rglob('*')):
        # Check if the file has one of the audio extensions
        if audio_file.suffix.lower() in audio_extensions:
            # Add the name of the file to the list
            audio_files.append(audio_file.name)

    return audio_files


def find_openvoice_ref_by_name(this_dir, filename):
    openvoice_models_base = _get_openvoice_dir(this_dir)
    models = get_openvoice_refs(this_dir)
    for model in models:
        if model == filename:
            return openvoice_models_base / model
    return None


def infer_rvc(pitch, index_rate, protect_voiceless, method, index_path, model_path, input_path, opt_path, filter_radius=3, resemple_rate=0, envelope_mix=0.25):
    f0method = method
    device = _get_v2v_device()
    protect = protect_voiceless

    # Historical parameter naming: callers pass model_path in `index_path` and optional index in `model_path`.
    actual_model_path = str(index_path) if index_path else ""
    actual_index_path = str(model_path) if model_path and str(model_path) != "None" else ""

    try:
        cmd = [
            _get_rvc_python(), '-m', 'rvc_python',
            '--input', str(input_path),
            '--model', actual_model_path,
            '--pitch', str(pitch),
            '--method', str(f0method),
            '--output', str(opt_path),
            '--index_rate', str(index_rate),
            '--device', device,
            '--protect', str(protect).lower(),
            '--filter_radius', str(filter_radius),
            '--resample_sr', str(resemple_rate),
            '--rms_mix_rate', str(envelope_mix),
        ]
        if actual_index_path:
            cmd.extend(['--index', actual_index_path])

        subprocess.run(cmd, check=False)
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False


def infer_rvc_batch(model_name, pitch, index_rate, protect_voiceless, method, index_path, model_path, paths, opt_path, filter_radius=3, resemple_rate=0, envelope_mix=0.25):
    f0method = method
    device = _get_v2v_device()
    protect = protect_voiceless

    actual_model_path = str(index_path) if index_path else ""
    actual_index_path = str(model_path) if model_path and str(model_path) != "None" else ""

    temp_dir = Path(os.getcwd()) / "temp" / "rvc"

    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    temp_dir.mkdir(parents=True, exist_ok=True)
    new_paths = []
    for file in paths:
        new_path = temp_dir / Path(file).name
        shutil.copy(file, new_path)
        new_paths.append(new_path)

    try:
        cmd = [
            _get_rvc_python(), '-m', 'rvc_python',
            '--dir', str(temp_dir),
            '--model', actual_model_path,
            '--pitch', str(pitch),
            '--method', str(f0method),
            '--output', str(opt_path),
            '--index_rate', str(index_rate),
            '--device', device,
            '--protect', str(protect).lower(),
            '--filter_radius', str(filter_radius),
            '--resample_sr', str(resemple_rate),
            '--rms_mix_rate', str(envelope_mix),
        ]
        if actual_index_path:
            cmd.extend(['--index', actual_index_path])

        subprocess.run(cmd, check=False)

        opt_parent = Path(opt_path).parent
        for file in glob.glob(f"{opt_parent}/*"):
            new_name = Path(file).stem + f"_rvc_{model_name}" + Path(file).suffix
            os.rename(file, opt_parent / new_name)
        return True

    except Exception as e:
        print(f"Error: {e}")
        return False


def infer_openvoice(input_path, ref_path, output_path):
    try:
        cmd = [
            _get_rvc_python(), '-m', 'openvoice_cli', "single",
            '-i', str(input_path),
            '-r', str(ref_path),
            '-o', str(output_path),
            "-d", _get_v2v_device(),
        ]

        subprocess.run(cmd, check=False)
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False
