"""Tesseract language models: language lists, scripts, and provisioning of missing models.

Models already installed for Tesseract are used as they are. A missing
model is downloaded from a pinned commit of ``tesseract-ocr/tessdata_fast``
into a user cache, verified against the size and SHA-256 recorded in
``data/tessdata_fast.json``, and moved into place atomically. Downloads are
disabled with ``DOCTEST_OCR_DOWNLOAD=0``; ``DOCTEST_TESSDATA_DIR`` sets the
cache directory.
"""
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
import urllib.parse
from contextlib import contextmanager
from functools import lru_cache
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

import pytesseract

from DocTest.Downloader import _open_url

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "eng"
_CODE = r"(?:script/[A-Za-z_]+|[a-z]{3}(?:_[a-z]+)*)"
_LANGUAGE = re.compile(rf"^{_CODE}(?:\+{_CODE})*$")
_DOWNLOAD_TIMEOUT = 120
_CHUNK = 64 * 1024
# Models are only ever fetched from this commit; the packaged manifest lists their sizes and SHA-256
MODEL_REPOSITORY = "tesseract-ocr/tessdata_fast"
MODEL_COMMIT = "87416418657359cb625c412a48b6e1d6d41c29bd"
_MODEL_BASE_URL = f"https://raw.githubusercontent.com/{MODEL_REPOSITORY}/{MODEL_COMMIT}/"
_MODEL_NAME = re.compile(r"^(?:script/)?[A-Za-z_]+$")


class OcrModelError(AssertionError):
    """A requested OCR language model is not available and could not be provisioned."""


def parse_language(value: Optional[str]) -> str:
    """A validated Tesseract language list (``deu``, ``deu+eng``, ``script/Latin``); English when empty."""
    language = (value or "").strip() or DEFAULT_LANGUAGE
    if not _LANGUAGE.match(language):
        raise AssertionError(
            f"'{value}' is not a valid OCR language. Use Tesseract language codes joined by '+', "
            f"for example 'deu', 'deu+eng' or 'chi_sim'.")
    return language


# --------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------

LANGUAGE_SCRIPTS: Dict[str, str] = {
    "ell": "Greek", "grc": "Greek",
    "rus": "Cyrillic", "ukr": "Cyrillic", "bul": "Cyrillic", "srp": "Cyrillic", "bel": "Cyrillic",
    "mkd": "Cyrillic", "kaz": "Cyrillic", "kir": "Cyrillic", "mon": "Cyrillic", "tgk": "Cyrillic",
    "tat": "Cyrillic", "uzb_cyrl": "Cyrillic", "aze_cyrl": "Cyrillic",
    "chi_sim": "Han", "chi_tra": "Han", "chi_sim_vert": "Han", "chi_tra_vert": "Han",
    "jpn": "Han Hiragana Katakana", "jpn_vert": "Han Hiragana Katakana",
    "kor": "Hangul", "kor_vert": "Hangul",          # Hanja are rare; Hangul text stays on glyph voting
    "ara": "Arabic", "fas": "Arabic", "urd": "Arabic", "pus": "Arabic", "snd": "Arabic", "uig": "Arabic",
    "heb": "Hebrew", "yid": "Hebrew",
    "hin": "Devanagari", "mar": "Devanagari", "nep": "Devanagari", "san": "Devanagari",
    "ben": "Bengali", "asm": "Bengali", "pan": "Gurmukhi", "guj": "Gujarati", "ori": "Oriya",
    "tam": "Tamil", "tel": "Telugu", "kan": "Kannada", "mal": "Malayalam", "sin": "Sinhala",
    "tha": "Thai", "lao": "Lao", "khm": "Khmer", "mya": "Myanmar", "bod": "Tibetan", "dzo": "Tibetan",
    "kat": "Georgian", "kat_old": "Georgian", "hye": "Armenian", "amh": "Ethiopic", "tir": "Ethiopic",
    "syr": "Syriac", "div": "Thaana", "chr": "Cherokee", "iku": "Canadian",
}
_SCRIPT_MODELS = {"HanS": "Han", "HanT": "Han", "Japanese": "Han Hiragana Katakana", "Hangul": "Hangul",
                  "Vietnamese": "Latin", "Fraktur": "Latin", "Canadian_Aboriginal": "Canadian"}

# Scripts whose glyphs are not one character each, or whose OCR does not separate words:
# pages that need OCR are read as a whole page instead of glyph by glyph.
PAGE_OCR_SCRIPTS = frozenset({
    "Han", "Hiragana", "Katakana", "Hebrew", "Arabic", "Devanagari", "Bengali", "Gurmukhi", "Gujarati",
    "Oriya", "Tamil", "Telugu", "Kannada", "Malayalam", "Sinhala", "Thai", "Lao", "Khmer", "Myanmar",
    "Tibetan", "Syriac", "Thaana"})

_NAME_SCRIPTS = (("LATIN", "Latin"), ("GREEK", "Greek"), ("CYRILLIC", "Cyrillic"), ("CJK", "Han"),
                 ("KANGXI", "Han"), ("HIRAGANA", "Hiragana"), ("KATAKANA", "Katakana"), ("HANGUL", "Hangul"),
                 ("ARABIC", "Arabic"), ("HEBREW", "Hebrew"), ("DEVANAGARI", "Devanagari"),
                 ("BENGALI", "Bengali"), ("GURMUKHI", "Gurmukhi"), ("GUJARATI", "Gujarati"), ("ORIYA", "Oriya"),
                 ("TAMIL", "Tamil"), ("TELUGU", "Telugu"), ("KANNADA", "Kannada"), ("MALAYALAM", "Malayalam"),
                 ("SINHALA", "Sinhala"), ("THAI", "Thai"), ("LAO", "Lao"), ("KHMER", "Khmer"),
                 ("MYANMAR", "Myanmar"), ("TIBETAN", "Tibetan"), ("GEORGIAN", "Georgian"),
                 ("ARMENIAN", "Armenian"), ("ETHIOPIC", "Ethiopic"), ("SYRIAC", "Syriac"), ("THAANA", "Thaana"))


@lru_cache(maxsize=64)
def language_scripts(language: str) -> FrozenSet[str]:
    """Scripts a Tesseract language list reads (unknown codes count as Latin)."""
    scripts = set()
    for code in language.split("+"):
        if code.startswith("script/"):
            name = code[len("script/"):].replace("_vert", "")
            scripts.update(_SCRIPT_MODELS.get(name, name).split())
        else:
            scripts.update(LANGUAGE_SCRIPTS.get(code, "Latin").split())
    return frozenset(scripts)


@lru_cache(maxsize=4096)
def char_script(char: str) -> Optional[str]:
    """Script of a letter, from its Unicode name; None for anything that is not a letter."""
    if len(char) != 1 or not unicodedata.category(char).startswith("L"):
        return None
    name = unicodedata.name(char, "")
    for prefix, script in _NAME_SCRIPTS:
        if name.startswith(prefix):
            return script
    return "Other"


# --------------------------------------------------------------------------
# Installed models and the cache
# --------------------------------------------------------------------------

_LISTING = re.compile(r'List of available languages in "(.*?)"')


@lru_cache(maxsize=8)
def installed_models(tessdata_dir: Optional[str] = None) -> Tuple[Optional[str], FrozenSet[str]]:
    """The tessdata directory Tesseract uses and the models it has there."""
    env = dict(os.environ)
    if tessdata_dir:
        env["TESSDATA_PREFIX"] = tessdata_dir
    result = subprocess.run([pytesseract.pytesseract.tesseract_cmd, "--list-langs"], capture_output=True,
                            text=True, env=env, timeout=60)
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    match = _LISTING.search(output)
    names = frozenset(line.strip() for line in output.splitlines()
                      if line.strip() and not line.startswith("List of") and " " not in line.strip())
    return (match.group(1) if match else tessdata_dir), names


def cache_directory() -> str:
    configured = os.environ.get("DOCTEST_TESSDATA_DIR")
    if configured:
        return configured
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "DocTest", "tessdata")
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Caches", "DocTest", "tessdata")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "doctest", "tessdata")


def downloads_allowed() -> bool:
    return os.environ.get("DOCTEST_OCR_DOWNLOAD", "1").strip().lower() not in ("0", "false", "no", "off")


@lru_cache(maxsize=1)
def manifest() -> Dict:
    with open(os.path.join(os.path.dirname(__file__), "data", "tessdata_fast.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _model_file(directory: str, model: str) -> str:
    return os.path.join(directory, *model.split("/")) + ".traineddata"


def _atomic_copy(source: str, target: str) -> None:
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".copy-", suffix=".part", dir=os.path.dirname(target))
    os.close(fd)
    try:
        shutil.copyfile(source, tmp)
        _replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _replace(tmp: str, target: str) -> None:
    try:
        os.replace(tmp, target)
    except PermissionError:
        # Windows: another process finished first and holds the file open; its file is just as good
        if not os.path.isfile(target):
            raise


def download_model(model: str, directory: str) -> str:
    """Download one model from the pinned commit into ``directory``, verified against the manifest."""
    entry = manifest()["models"].get(model)
    if entry is None or not _MODEL_NAME.match(model):
        raise OcrModelError(f"'{model}' is not a known Tesseract language model")
    size, digest = entry
    url = _MODEL_BASE_URL + urllib.parse.quote(model, safe="/") + ".traineddata"
    target = _model_file(directory, model)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    logger.info("Downloading Tesseract language model %s (%d kB) into %s", model, size // 1024, directory)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(target)}-", suffix=".part",
                               dir=os.path.dirname(target))
    os.close(fd)
    try:
        sha, received = hashlib.sha256(), 0
        with _open_url(url, timeout=_DOWNLOAD_TIMEOUT) as response, open(tmp, "wb") as out:
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                received += len(chunk)
                if received > size:
                    raise OcrModelError(f"the download of '{model}' is larger than the expected {size} bytes")
                sha.update(chunk)
                out.write(chunk)
        if received != size or sha.hexdigest() != digest:
            raise OcrModelError(f"the download of '{model}' does not match its expected size and SHA-256")
        _replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target


_provision_lock = threading.Lock()


def ensure_models(language: str) -> Optional[str]:
    """The tessdata directory to use for ``language``: None when Tesseract's own has every model.

    Otherwise every requested model is placed in the cache directory (installed
    ones copied, missing ones downloaded) and that directory is returned.
    """
    models = language.split("+")
    system_dir, installed = installed_models()
    if all(model in installed for model in models):
        return None
    cache = cache_directory()
    with _provision_lock:
        problems: List[str] = []
        for model in models:
            target = _model_file(cache, model)
            if os.path.isfile(target):
                continue
            if model in installed and system_dir and os.path.isfile(_model_file(system_dir, model)):
                _atomic_copy(_model_file(system_dir, model), target)
            elif model not in manifest()["models"]:
                problems.append(f"'{model}' is not installed and is not a known Tesseract language model")
            elif not downloads_allowed():
                problems.append(f"'{model}' is not installed and automatic downloads are disabled "
                                f"(DOCTEST_OCR_DOWNLOAD)")
            else:
                try:
                    download_model(model, cache)
                except (OSError, ValueError, OcrModelError) as exc:
                    problems.append(f"'{model}' could not be downloaded: {exc}")
        if problems:
            raise OcrModelError(
                "OCR language model(s) unavailable: " + "; ".join(problems) + ". Install the model(s) for "
                "Tesseract (for example 'apt install tesseract-ocr-<lang>', or copy <lang>.traineddata from "
                f"https://github.com/tesseract-ocr/tessdata_fast into {system_dir or 'the tessdata directory'}), "
                f"or place them in {cache} (set DOCTEST_TESSDATA_DIR to use another directory).")
    return cache


_environment_lock = threading.RLock()


@contextmanager
def tesseract_environment(tessdata_dir: Optional[str]) -> Iterator[None]:
    """Point Tesseract at ``tessdata_dir`` for the duration of the block (via TESSDATA_PREFIX).

    ``--tessdata-dir`` cannot be used: pytesseract keeps the quotes of a quoted
    path on Windows, so paths with spaces fail.
    """
    if not tessdata_dir:
        yield
        return
    with _environment_lock:
        previous = os.environ.get("TESSDATA_PREFIX")
        os.environ["TESSDATA_PREFIX"] = tessdata_dir
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = previous
