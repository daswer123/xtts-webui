# XTTS Studio UI

Лёгкий студийный SPA-фронтенд без Gradio для новой линейки **XTTS WebUI v2** и **XTTS Finetune WebUI v2** на **React 19 + TypeScript + Vite + Tailwind CSS v4**. Конечным пользователям не нужен Node.js — собранный `dist/` раздаётся прямо из FastAPI.

![Экран Студии](docs/assets/studio.png)

## Возможности

- **Студия (Text2Voice):** редактор текста (счётчик символов/слов/длительности, `Ctrl+Enter`, перетаскивание `.txt`), библиотека голосов (поиск, прослушка в 1 клик, встроенные и пользовательские голоса, drag-and-drop загрузка `WAV / MP3 / FLAC`, запись с микрофона), складная правая панель параметров (`Speed`, `Temperature`, `Top-K`, `Top-P`, `Repetition/Length penalty`, автоопределение языка, пресеты `Natural / Expressive / Stable`, постпроцессинг `Denoise / Resemble / RVC`), нижний sticky аудио-плеер с waveform и стримингом, лента истории генераций.
- **Пакет и субтитры:** очередь `.txt` / `.srt` / `.ass`, тумблер синхронизации таймингов субтитров, живой SSE-прогресс по каждому файлу, Cancel/Retry, скачивание ZIP.
- **Voice2Voice и утилиты:** вкладки **RVC / OpenVoice**, **Resemble Enhance** и **Audio Translate**, управляемые флагами `capabilities` из `/api/v2/health`.
- **Менеджер моделей:** список базовых и дообученных чекпоинтов, размер, переключение в 1 клик, импорт `.zip` из Finetune.
- **Режим дообучения (3-шаговый визард для `xtts-finetune-webui` v2):** переключение `mode: "webui" | "finetune"`:
  1. **Датасет** — загрузка аудио, выбор языка и Whisper-модели, SSE-прогресс, предпрослушка сегментов, скачивание `dataset.zip`.
  2. **Обучение и оптимизация** — профили VRAM (`8 / 12 / 24 ГБ`), слайдеры эпох/batch/grad_accum, live SVG-график `train_loss / eval_loss`, бейдж GPU/VRAM, живой лог, Stop и 1-клик Optimize.
  3. **Тест и экспорт** — прослушка обученной модели, экспорт `.zip` или установка прямо в `models/`.
- **Интернационализация (`EN / RU`):** мгновенный переключатель в шапке.
- **Встроенный Demo / Mock-режим:** при `VITE_MOCK_API=1` или недоступности бэкенда интерфейс автоматически переходит в интерактивный демо-режим с синтезом проигрываемого WAV и симуляцией SSE.

| Пакет и субтитры | Визард дообучения |
| --- | --- |
| ![Пакет и субтитры](docs/assets/batch.png) | ![Дообучение](docs/assets/finetune.png) |

## Подключение к FastAPI (без Node.js у пользователя)

```python
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

app = FastAPI()
# Сначала подключите роуты /api/v2/* ...

DIST_DIR = Path(__file__).parent / "xtts-studio-ui" / "dist"
app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="studio-ui")
```

## Разработка и сборка

```bash
npm install
npm run dev          # Dev-сервер с прокси /api → http://127.0.0.1:8010
npm run typecheck    # Проверка типов (tsc --noEmit)
npm run build        # Продакшен-сборка в dist/
VITE_MOCK_API=1 npm run preview
```

## Лицензия

MIT — см. [LICENSE](LICENSE).
