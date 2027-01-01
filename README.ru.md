<div align="center">

# XTTS-WebUI

**Клонирование голоса, пакетная озвучка, перевод речи с сохранением голоса и нейросетевая постобработка — в одном локальном веб-интерфейсе.**

[English](README.md) | **Русский** | [Português](README_pt-BR.md)

![Python](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%20--%202.8%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4.43%2B-FF7C00)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Maintenance%20%2F%20Community-blue)

<br>

![Интерфейс XTTS-WebUI](https://github.com/daswer123/xtts-webui/assets/22278673/89eb50c5-9a1e-41cf-8ae9-b734761716a6)

</div>

> **Статус проекта:** XTTS-WebUI находится в режиме **поддержки совместимости (maintenance / community-supported)**. Совместимость с Python 3.10–3.12, PyTorch 2.6+ (включая RTX 50xx / CUDA 12.8) и актуальными `coqui-tts` / `gradio` поддерживается, новые крупные функции не планируются.
>
> **Нужно дообучить свой голос XTTS?** Встроенная вкладка Train отключена — используй отдельный [xtts-finetune-webui](https://github.com/daswer123/xtts-finetune-webui), а готовую папку с моделью просто скопируй в `models/`.

---

| | | |
| :--- | :--- | :--- |
| **[🎙️ Клонирование и пакетная озвучка](#что-умеет)**<br>17 языков, мульти-сэмплы, озвучка `.txt` и субтитров `.srt`/`.ass` | **[🌍 Перевод речи](#что-умеет)**<br>Транскрибация, перевод и дубляж голосом оригинала | **[🎛️ Нейросетевая доработка](#конвертация-голоса-и-улучшение-звука)**<br>RVC, OpenVoice и Resemble Enhance в один клик |
| **[⚡ Быстрая установка](#установка)**<br>Windows, Linux, RTX 50xx (CUDA 12.8), CPU, Docker и Colab | **[🔌 Офлайн и 6 ГБ VRAM](#совместимость-и-советы)**<br>Запускается без интернета после загрузки весов, работает на CPU | **[🛠️ Флаги запуска](#параметры-запуска)**<br>Гибкая настройка хоста, порта, устройства, моделей и модулей |

---

## Что умеет

### Клонируй голос за секунды — или озвучь целую книгу
Загрузи короткий чистый образец голоса (или целую папку сэмплов для точного попадания в тембр), выбери любой из 17 языков и жми Generate. Нужно озвучить десятки файлов? Переключайся на **Batch** для папок с `.txt` или **Subtitles** для `.srt`/`.ass` с синхронизацией таймингов.

### Переводи аудио, не теряя голос спикера
Загрузи дорожку на одном языке и получи дубляж на другом: WhisperX распознаёт речь, переводчик переводит текст (есть двухшаговый режим с ручной правкой перед озвучкой), а XTTS озвучивает его тем же голосом и сохраняет готовые субтитры `.srt`/`.ass`.

### Конвертация голоса и улучшение звука
Результат XTTS можно прогнать через дополнительные нейросети прямо в цепочке — или использовать их отдельно на вкладках **Voice2Voice** и **Tools**:
- **RVC** — перенос синтезированного голоса на любую модель `.pth` (+ опциональный `.index`) с флагом `--rvc`
- **OpenVoice** — перенос тембра на выбранный референс с флагом `--rvc`
- **Resemble Enhance** — нейросетевое шумоподавление и студийное улучшение референса или итогового файла
- **Очистка звука** — шумодав, компрессор, эквалайзер и обрезка тишины из коробки

### Всё остальное, к чему ты привык (да, это тоже есть)
| | | | |
| :--- | :--- | :--- | :--- |
| 17 языков XTTSv2 | Встроенные голоса Coqui | Свои дообученные модели | Папки с несколькими сэмплами |
| Автоопределение языка | Тонкая настройка генерации | Режим экономии VRAM | Видео с волновой формой |
| Опциональный DeepSpeed | Интерфейс EN / RU / PT-BR | Изолированный venv для RVC | Полностью офлайн-запуск |

---

## Установка

**Что понадобится:**
- **Python 3.10, 3.11 или 3.12**
- **FFmpeg** в системном `PATH`
- **Видеокарта NVIDIA (от 6 ГБ VRAM)** для быстрой работы или **CPU** (`--device cpu`)

### Windows (рекомендуется)
1. Склонируй или скачай репозиторий.
2. Запусти `install.bat` — скрипт создаст `venv`, поставит PyTorch (CUDA 12.4) и все зависимости.
3. Запусти `start_xtts_webui.bat` (можно передавать флаги, например `start_xtts_webui.bat --rvc --lowvram`).

> **Портативная сборка для Windows (старая CUDA 11.8 / RTX 20xx–40xx):** [Скачать с Hugging Face](https://huggingface.co/daswer123/xtts_portable/resolve/main/xtts-webui-v1_0-portable.zip?download=true). Для видеокарт RTX 50xx (Blackwell / CUDA 12.8) используй обычную установку ниже.

### Linux
```bash
git clone https://github.com/daswer123/xtts-webui
cd xtts-webui
./install.sh
./start_xtts_webui.sh
```
При необходимости можно переопределить индекс PyTorch (например, под RTX 50xx или CPU):
```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 ./install.sh
# или только CPU:
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu ./install.sh
```

### Ручная установка (Windows / Linux / RTX 50xx / CPU)
```bash
git clone https://github.com/daswer123/xtts-webui
cd xtts-webui
python3 -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows:     venv\Scripts\activate

pip install --upgrade pip

# 1. Поставь PyTorch под своё железо:
# CUDA 12.4 (RTX 20xx/30xx/40xx):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# CUDA 12.8 (RTX 50xx / Blackwell):
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
# Только CPU:
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2. Поставь зависимости WebUI:
pip install -r requirements.txt

# 3. Запусти:
python app.py
```

### Docker
Готового образа в реестре нет, но запуск в официальном контейнере PyTorch занимает одну команду:
```bash
docker run --gpus all -it --rm -p 8010:8010 \
  -v "$PWD":/workspace -w /workspace \
  pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
  bash -c "apt-get update && apt-get install -y ffmpeg && pip install -r requirements.txt && python app.py -hs 0.0.0.0 -p 8010 --no-browser"
```

### Google Colab
Запуск в браузере без локальной установки: [Google Colab](https://colab.research.google.com/drive/1MrzAYgANm6u79rCCQQqBSoelYGiJ1qYL).

---

## Совместимость и советы

- **PyTorch 2.6+ (`weights_only`):** встроенный слой совместимости автоматически корректно загружает чекпоинты XTTS-v2, Resemble Enhance и WhisperX на PyTorch 2.6 / 2.7 / 2.8+.
- **Python 3.10–3.12:** используются актуальные `coqui-tts`, `gradio>=4.43,<5`, `rvc-python>=0.2.0` и `openvoice-cli>=0.0.6`.
- **Офлайн-режим:** после первого скачивания весов XTTS в папку `models/` интерфейс запускается и генерирует **полностью без интернета** — Silero и онлайн-переводчики подгружаются лениво только при реальном обращении.
- **DeepSpeed опционален:** добавляй `--deepspeed` только если ускорение действительно нужно (готовые колёса под Windows есть для Python 3.10–3.11 + CUDA 11.8; на новых версиях PyTorch отлично работает и без него).
- **Запуск на CPU:** `python app.py --device cpu`.
- **Дообученные модели:** положи папку с `config.json`, `model.pth`, `vocab.json` (и опционально `speakers_xtts.pth`) в `models/<имя_модели>/` — она появится в верхнем выпадающем списке (или укажи `-v <имя_модели>`).
- **Модели RVC и OpenVoice:** запускай с флагом `--rvc`. Каждую RVC-модель клади в отдельную папку `voice2voice/rvc/<имя_модели>/` (`.pth` + опциональный `.index`), а референсы OpenVoice — в `voice2voice/openVoice/`.

---

## Параметры запуска

| Флаг | По умолчанию | Описание |
| :--- | :--- | :--- |
| `-hs`, `--host` | `127.0.0.1` | Адрес хоста |
| `-p`, `--port` | `8010` | Порт веб-интерфейса |
| `-d`, `--device` | `cuda` | Устройство (`cuda` или `cpu`) |
| `-sf`, `--speaker_folder` | `speakers/` | Папка с референсными голосами |
| `-o`, `--output` | `output/` | Папка для сохранения результатов |
| `-l`, `--language` | `Auto` | Язык интерфейса (`Auto`, `en_US`, `ru_RU`, `pt_BR`) |
| `-ms`, `--model-source` | `local` | `local` (полный контроль параметров) или `api` |
| `-v`, `--version` | `v2.0.2` | Версия XTTS (`v2.0.2`, `v2.0.3`, `main`) или имя папки в `models/` |
| `--lowvram` | `False` | Выгружать модель в RAM между генерациями |
| `--deepspeed` | `False` | Включить опциональное ускорение DeepSpeed |
| `--rvc` | `False` | Включить модули RVC и OpenVoice (изолированный `venv/rvc_venv`) |
| `--share` | `False` | Создать публичную ссылку Gradio |
| `--no-browser` | `False` | Не открывать браузер автоматически при запуске |

---

## Лицензия

MIT — см. [LICENSE](LICENSE).
