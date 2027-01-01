@echo off
setlocal

python -m venv venv
call venv\Scripts\activate.bat

python -m pip install --upgrade pip

echo Installing PyTorch (CUDA 12.4 by default; edit index-url for cu128 on RTX 50xx or cpu)...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

echo Installing XTTS-WebUI v2.0.0 core dependencies (FastAPI + xtts-core, no Node.js required)...
pip install -r requirements.txt

echo.
echo Optional plugins (RVC, OpenVoice, Audio Translate): pip install -r requirements-plugins.txt
echo Install complete. Run start_xtts_webui.bat to launch http://127.0.0.1:8010
pause
