import json
import locale
import os
from pathlib import Path

LOCALE_DIR = Path(__file__).resolve().parent / "locale"


def load_language_list(language):
    with open(LOCALE_DIR / f"{language}.json", "r", encoding="utf-8") as f:
        language_list = json.load(f)
    return language_list


def _detect_system_language():
    try:
        lang = locale.getlocale()[0]
    except Exception:
        lang = None
    if not lang:
        lang = os.getenv("LC_ALL") or os.getenv("LANG") or ""
        lang = lang.split(".")[0]
    return lang or "en_US"


class I18nAuto:
    def __init__(self, language=None):
        if language is None:
            language = os.getenv("LANGUAGE", "Auto")

        if language in ["Auto", None, ""]:
            language = _detect_system_language()
        if not (LOCALE_DIR / f"{language}.json").exists():
            language = "en_US"
        self.language = language
        self.language_map = load_language_list(language)

    def __call__(self, key):
        return self.language_map.get(key, key)

    def __repr__(self):
        return "Use Language: " + self.language
