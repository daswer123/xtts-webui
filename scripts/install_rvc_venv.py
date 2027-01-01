import os
import subprocess
import sys
from pathlib import Path


def get_rvc_venv_python(base_dir: Path | str = Path("venv") / "rvc_venv") -> Path:
    base = Path(base_dir)
    if sys.platform == "win32":
        return base / "Scripts" / "python.exe"
    return base / "bin" / "python"


def install_rvc_venv(venv_dir: str = "venv/rvc_venv") -> None:
    venv_path = Path(venv_dir)
    if not venv_path.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)

    rvc_python = str(get_rvc_venv_python(venv_path))
    commands = [
        [rvc_python, "-m", "pip", "install", "--upgrade", "pip"],
        [rvc_python, "-m", "pip", "install", "rvc-python>=0.2.0", "openvoice-cli>=0.0.6"],
    ]

    torch_index_url = os.getenv("XTTS_TORCH_INDEX_URL", "").strip()
    if torch_index_url:
        commands.append(
            [
                rvc_python,
                "-m",
                "pip",
                "install",
                "torch",
                "torchaudio",
                "--index-url",
                torch_index_url,
            ]
        )

    for cmd in commands:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    install_rvc_venv()
