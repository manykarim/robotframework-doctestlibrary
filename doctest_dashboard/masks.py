"""masks.json I/O: schema-exact load/save with the library's own parser.

Normalization goes through ``DocTest.IgnoreAreaManager`` so the dashboard
accepts exactly what the library accepts (JSON file, inline list/dict,
JSON string, or the ``top:10;bottom:10`` shorthand) — and never invents a
schema of its own. Exports are pretty-printed JSON with stable key order
to keep git diffs clean.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, List

from DocTest.IgnoreAreaManager import IgnoreAreaManager
from DocTest.MaskValidation import validate_ignore_areas

# Canonical key order for exported mask entries (extras keep insertion order)
KEY_ORDER = [
    "page", "name", "type",
    "x", "y", "width", "height", "unit",
    "location", "percent",
    "pattern", "xoffset", "yoffset",
]


class MaskError(Exception):
    pass


PATTERN_TYPES = {"pattern", "line_pattern", "word_pattern"}


def validate_masks(masks: Any) -> None:
    """Reject masks the library would reject, with the library's message.

    Called on every input path that feeds masks into the comparison engine
    (preview, recompare, save), so a problem is answered as a client error
    instead of failing inside a worker process. Intentionally NOT applied
    when loading existing files, so a broken file can still be opened and
    repaired in the editor.
    """
    validate_ignore_areas(normalize_masks(masks))


# kept for callers of the earlier, pattern-only check
validate_pattern_masks = validate_masks


def normalize_masks(raw: Any) -> List[dict]:
    """Normalize any library-accepted mask input into a list of dicts."""
    if raw is None:
        return []
    if isinstance(raw, str) and raw.strip().lower().endswith(".json"):
        # the library would read that file; the dashboard only reads mask
        # files through the root-checked file endpoints
        raise MaskError("Send the masks themselves, not a mask file path")
    try:
        masks = IgnoreAreaManager(mask=raw).read_ignore_areas()
    except (ValueError, FileNotFoundError) as error:
        raise MaskError(str(error)) from error
    if not isinstance(masks, list):
        raise MaskError("Mask input did not normalize to a list")
    for entry in masks:
        if not isinstance(entry, dict):
            raise MaskError(f"Mask entry is not an object: {entry!r}")
        if "type" not in entry:
            raise MaskError(f"Mask entry has no 'type': {entry!r}")
    return masks


def load_mask_file(path: Path) -> List[dict]:
    path = Path(path)  # NOSONAR: paths are confined to configured roots (config.is_within_roots, symlink-safe resolve) and covered by traversal tests
    if not path.is_file():
        raise FileNotFoundError(f"Mask file not found: {path}")
    try:
        masks = IgnoreAreaManager(ignore_area_file=str(path)).read_ignore_areas()
    except ValueError as error:  # not valid JSON
        raise MaskError(str(error)) from error
    return masks if isinstance(masks, list) else [masks]


def _ordered(entry: dict) -> dict:
    ordered = {key: entry[key] for key in KEY_ORDER if key in entry}
    ordered.update({key: value for key, value in entry.items() if key not in ordered})
    return ordered


def dumps_masks(masks: List[dict]) -> str:
    return json.dumps([_ordered(entry) for entry in masks], indent=4) + "\n"


def save_mask_file(path: Path, masks: List[dict]) -> str:
    """Atomically write masks (temp + rename), keeping a ``.bak`` of the
    previous content. Returns the SHA-256 of the new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = dumps_masks(masks)
    if path.exists():
        shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))  # NOSONAR: paths are confined to configured roots (config.is_within_roots, symlink-safe resolve) and covered by traversal tests
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)  # NOSONAR: paths are confined to configured roots (config.is_within_roots, symlink-safe resolve) and covered by traversal tests
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
