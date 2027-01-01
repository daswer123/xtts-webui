# XTTS-WebUI v2.0

<div align="center">

**Быстрая локальная студия для Coqui XTTS v2 — на базе FastAPI, `xtts-core` и встроенного Studio SPA (Node.js НЕ требуется).**

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20xtts--core-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Без Node.js](https://img.shields.io/badge/Frontend-Встроенный%20SPA%20(без%20Node.js)-22C55E)](#быстрый-старт)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · Русский · [Português](README_pt-BR.md)

</div>

---

![XTTS-WebUI v2 Студия](docs/assets/studio.png)

## Что нового в v2.0.0

- **Gradio полностью заменён на FastAPI + встроенный Studio SPA** — плеер с волновой формой, мгновенное переключение вкладок, горячие клавиши, RU/EN интерфейс и никаких конфликтов Gradio.
- **Node.js не нужен** — собранный фронтенд уже лежит в `web/dist/` и раздаётся напрямую из `python app.py` на `http://127.0.0.1:8010`.
- **Движок `xtts-core>=0.1.0`** — потокобезопасный инференс, кэш латентов голоса, потоковый WAV-стриминг, совместимость с PyTorch 2.6+ и пресеты под объём VRAM (`8gb`, `12gb`, `24gb`).
- **Чистые зависимости** — из `requirements.txt` убрано ~20 устаревших и конфликтных пакетов. Опциональные плагины (**RVC / OpenVoice**, **Resemble Enhance**, **Audio Translate**) вынесены в `requirements-plugins.txt` и `pyproject.toml` extras.

![XTTS-WebUI v2 Пакетная озвучка и субтитры](docs/assets/batch.png)

---

## Возможности

- **Text2Voice и стриминг** — озвучка на 17 языках, потоковая генерация WAV (`/api/v2/tts/stream`), пресеты (`Natural`, `Expressive`, `Stable`), автоопределение языка и история дублей.
- **Библиотека голосов** — загрузка `.wav` / `.mp3` / `.ogg` / `.flac` сэмплов, прослушивание прямо в браузере и безопасное удаление.
- **Пакетная озвучка и субтитры (`.txt`, `.srt`, `.ass`)** — пакетная обработка файлов с прогрессом через SSE, синхронизацией по таймингам субтитров и выгрузкой в ZIP.
- **Менеджер моделей** — переключение официальных чекпоинтов (`v2.0.2`, `v2.0.3`, `main`), импорт дообученных `.zip` моделей и удаление ненужных локальных чекпоинтов.
- **Опциональные плагины (флаги запуска и `capabilities` в `/api/v2/health`)**:
  - **Voice2Voice (RVC и OpenVoice)** — включается флагом `--rvc`
  - **Resemble Enhance** — шумоподавление и студийное улучшение звука (`--resemble`)
  - **Audio Translate** — транскрибация Whisper + перевод + озвучка XTTS (`--translate`)

---

## Быстрый старт

### 1. Установка (Linux / macOS)

```bash
git clone https://github.com/daswer123/xtts-webui.git
cd xtts-webui
chmod +x install.sh start_xtts_webui.sh
./install.sh
./start_xtts_webui.sh
```

> Выбор сборки PyTorch:
> `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./install.sh` (RTX 50xx) или `.../cpu` (только CPU).
> Установка вместе с опциональными плагинами: `INSTALL_PLUGINS=1 ./install.sh`.

### 2. Установка (Windows)

```bat
git clone https://github.com/daswer123/xtts-webui.git
cd xtts-webui
install.bat
start_xtts_webui.bat
```

Откройте **http://127.0.0.1:8010** в браузере.

### 3. Docker

```bash
docker build -t xtts-webui:2.0.0 .
docker run --gpus all -p 8010:8010 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/speakers:/app/speakers \
  -v $(pwd)/output:/app/output \
  xtts-webui:2.0.0
```

---

## Аргументы командной строки

```bash
python app.py [OPTIONS]
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `-hs`, `--host` | `127.0.0.1` | Хост сервера |
| `-p`, `--port` | `8010` | HTTP-порт |
| `-d`, `--device` | `auto` | `auto`, `cuda`, `cpu`, `mps` или `cuda:0` |
| `-v`, `--version` | `v2.0.2` | Версия XTTS или имя локальной папки в `models/` |
| `-sf`, `--speaker_folder` | `speakers` | Папка с образцами голосов |
| `-o`, `--output` | `output` | Папка для готового аудио и ZIP-архивов |
| `-m`, `--models-dir` | `models` | Папка для моделей |
| `--vram-profile` | `None` | Профиль видеопамяти: `8gb`, `12gb`, `24gb` |
| `--lowvram` | `False` | Выгружать модель в RAM между запросами |
| `--deepspeed` | `False` | Включить опциональное ускорение DeepSpeed |
| `--rvc` | `False` | Включить плагин RVC / OpenVoice |
| `--resemble` | `False` | Включить плагин Resemble Enhance |
| `--translate` | `False` | Включить плагин Audio Translate |
| `--no-browser` | `False` | Не открывать браузер автоматически |

---

## REST API (`/api/v2/*`)

| Метод | Эндпоинт | Назначение |
|---|---|---|
| `GET` | `/api/v2/health` | Статус, VRAM GPU, активная модель и активные `capabilities` |
| `GET` / `POST` | `/api/v2/voices` | Список голосов и загрузка нового сэмпла |
| `GET` / `DELETE` | `/api/v2/voices/{id}/sample` · `/api/v2/voices/{id}` | Предпрослушивание и удаление голоса |
| `POST` | `/api/v2/tts/synthesize` | Синтез речи → `AudioTrack` + пики волновой формы |
| `POST` | `/api/v2/tts/stream` | Потоковый синтез 16-bit PCM WAV |
| `GET` | `/api/v2/history` · `/api/v2/tts/history` | История сгенерированных дублей |
| `POST` | `/api/v2/batch/start` · `/api/v2/jobs/batch` | Пакетная озвучка `.txt`/`.srt`/`.ass` (SSE-прогресс + ZIP) |
| `GET` / `POST` / `DELETE` | `/api/v2/models` · `/{id}/activate` · `/import` | Управление, переключение, импорт и удаление моделей |
| `POST` | `/api/v2/tools/{rvc,openvoice,resemble,translate}` | Запуск опциональных плагинов обработки и перевода аудио |

Интерактивная документация OpenAPI доступна по адресу `http://127.0.0.1:8010/docs`.

---

## Лицензия

MIT License — см. [LICENSE](LICENSE).
