"""Validation of mask (ignore area) definitions and of keyword arguments.

A mistake in a mask or an argument name must never silently change what is
compared (issues #162, #179, #180): invalid masks raise ``ValueError`` naming
the mask and the problem, unknown arguments are reported with a suggestion.
"""

import difflib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Union

MASK_TYPES = ("area", "coordinates", "line_pattern", "pattern", "word_pattern")
PATTERN_TYPES = ("line_pattern", "pattern", "word_pattern")
TYPE_ALIASES = {"coordinate": "coordinates"}
LOCATIONS = ("bottom", "left", "right", "top")
UNITS = ("cm", "mm", "pt", "px")


def suggestion(value: Any, choices: Iterable[str]) -> str:
    """`` (did you mean 'x'?)`` for a close match, else an empty string."""
    matches = difflib.get_close_matches(str(value), list(choices), n=1, cutoff=0.6)
    return f" (did you mean '{matches[0]}'?)" if matches else ""


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_page(value: Any) -> Union[int, str]:
    """A mask's ``page``: a positive page number, or ``"all"`` (the default)."""
    if value is None:
        return "all"
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "all":
            return "all"
        if text.isdigit() and int(text) >= 1:
            return int(text)
    elif isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    raise ValueError(f"page must be a page number (1, 2, ...) or 'all', got {value!r}")


def mask_applies_to_page(mask: Dict[str, Any], page_number: int) -> bool:
    page = normalize_page(mask.get("page", "all"))
    return page == "all" or page == page_number


def _problem(mask: Dict[str, Any]) -> Optional[str]:
    """What is wrong with a mask, or None when it is valid."""
    kind = mask.get("type")
    if kind not in MASK_TYPES:
        return f"unknown type {kind!r}; expected one of {', '.join(MASK_TYPES)}" + suggestion(kind, MASK_TYPES)
    try:
        normalize_page(mask.get("page", "all"))
    except ValueError as error:
        return str(error)
    if kind == "area":
        location = mask.get("location")
        if location not in LOCATIONS:
            hint = suggestion(location, LOCATIONS) if location else (
                "; to mask a whole page use \"location\": \"top\", \"percent\": 100"
            )
            return f"location must be one of {', '.join(LOCATIONS)}, got {location!r}" + hint
        percent = _number(mask.get("percent", 10))
        if percent is None or not 0 <= percent <= 100:
            return f"percent must be a number from 0 to 100, got {mask.get('percent')!r}"
    elif kind == "coordinates":
        for key in ("x", "y", "width", "height"):
            value = _number(mask.get(key))
            if value is None:
                return f"{key} must be a number, got {mask.get(key)!r}"
            if key in ("width", "height") and value < 0:
                return f"{key} must not be negative, got {mask.get(key)!r}"
        unit = mask.get("unit", "px")
        if unit not in UNITS:
            return f"unit must be one of {', '.join(UNITS)}, got {unit!r}" + suggestion(unit, UNITS)
    else:
        pattern = mask.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return "pattern must be a non-empty regular expression"
        try:
            re.compile(pattern)
        except re.error as error:
            return f"invalid regular expression {pattern!r}: {error}"
        for key in ("xoffset", "yoffset"):
            if key in mask and _number(mask[key]) is None:
                return f"{key} must be a number, got {mask[key]!r}"
    return None


def validate_ignore_areas(masks: Optional[List[Any]]) -> List[Dict[str, Any]]:
    """Validated copies of ``masks``; the only rewrite is the ``coordinate`` alias.

    Raises ``ValueError`` naming the first invalid mask, its position and the
    problem. Extra keys (``name``, ...) are allowed.
    """
    validated = []
    for index, mask in enumerate(masks or [], start=1):
        if not isinstance(mask, dict):
            raise ValueError(f"Invalid mask #{index} {mask!r}: a mask must be an object")
        copy = dict(mask)
        if copy.get("type") in TYPE_ALIASES:
            copy["type"] = TYPE_ALIASES[copy["type"]]
        problem = _problem(copy)
        if problem:
            raise ValueError(f"Invalid mask #{index} {json.dumps(mask, default=str)}: {problem}")
        validated.append(copy)
    return validated


def unknown_arguments_message(keyword: str, unknown: Iterable[str], known: Iterable[str]) -> str:
    """Warning text for keyword arguments a keyword does not know."""
    known = sorted(known)
    parts = [f"'{key}'" + suggestion(key, known) for key in sorted(unknown)]
    return f"{keyword}: unknown argument(s) {', '.join(parts)} ignored"
