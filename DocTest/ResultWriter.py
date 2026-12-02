"""Machine-readable comparison result sidecars (schema v1).

When ``result_json`` is enabled on ``VisualTest`` or ``PdfTest``, every
comparison writes a JSON sidecar to ``{OUTPUT_DIR}/doctest_results/`` and
logs a single ``DOCTEST_RESULT: <relative path>`` message. The sidecar is
the machine-readable counterpart of the human-oriented log and is consumed
by external tooling such as the doctest-dashboard.
"""

import json
import os
import platform
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from DocTest import image_io

SCHEMA_VERSION = 1
RESULTS_DIR_NAME = "doctest_results"
RESULT_LOG_PREFIX = "DOCTEST_RESULT:"
RUN_MANIFEST_NAME = "run.json"
THUMB_WIDTH = 240


RESULT_JSON_VARIABLE = "${DOCTEST_RESULT_JSON}"


def switch_is_on(value: Any) -> bool:
    """Robot Framework truth rules: ``False``, ``No``, ``Off``, ``0``,
    ``None`` and the empty string (any case) are false, unlike ``bool()``."""
    from robot.utils import is_truthy

    return is_truthy(value)


def robot_variable(name: str, default: Any = None) -> Any:
    """Value of a Robot variable, or ``default`` when Robot is not running."""
    try:
        from robot.libraries.BuiltIn import BuiltIn

        return BuiltIn().get_variable_value(name, default)
    except Exception:  # RobotNotRunningError and friends: library used from Python
        return default


def result_json_enabled(explicit: Any = None) -> bool:
    """Whether a comparison writes a sidecar: an explicit library setting wins,
    otherwise ``${DOCTEST_RESULT_JSON}`` decides when the comparison runs."""
    if explicit is not None:
        return switch_is_on(explicit)
    return switch_is_on(robot_variable(RESULT_JSON_VARIABLE, False))


_IMAGE_MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"GIF8", b"BM")
_FORMAT_HEAD_BYTES = 64 * 1024


def document_format(path) -> Optional[str]:
    """Format of a compared document from its content: ``pdf``, ``image``,
    ``pcl5``, ``pclxl``, ``ps``, or None when the content is none of these.

    Extensions are not used: spool files are often named ``.prn``, ``.spl`` or
    have no extension. Print jobs are classified after their PJL prefix.
    """
    try:
        with open(path, "rb") as file:
            head = file.read(_FORMAT_HEAD_BYTES)
    except (OSError, TypeError, ValueError):
        return None
    if head.startswith(b"%PDF") or (not head.startswith(b"%!") and b"%PDF-" in head[:1024]):
        return "pdf"
    if head.startswith(_IMAGE_MAGIC):
        return "image"
    from DocTest.PrintJobParsing import split_jobs

    for segment in split_jobs(head):
        if not segment.data:
            continue
        if segment.language == "PCLXL":
            return "pclxl"
        if segment.language == "POSTSCRIPT":
            return "ps"
        payload = segment.data.lstrip(b"\x00\x04\r\n\t ")
        # language sniffing falls back to PCL 5 for any bytes: require PJL or an escape sequence
        if segment.language == "PCL5" and (segment.pjl or payload.startswith(b"\x1b")):
            return "pcl5"
        return None
    return None


def ensure_run_manifest(output_directory) -> None:
    """Write ``doctest_results/run.json`` once per run: environment metadata
    for run naming and OCR-parity display in external tooling."""
    results_dir = Path(output_directory) / RESULTS_DIR_NAME
    manifest_path = results_dir / RUN_MANIFEST_NAME
    if manifest_path.exists():
        return
    results_dir.mkdir(parents=True, exist_ok=True)

    def _version_of(getter):
        try:
            return str(getter())
        except Exception:
            return None

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "started": datetime.now().isoformat(timespec="seconds"),
        "doctest_version": _version_of(
            lambda: __import__("DocTest").__version__),
        "robotframework_version": _version_of(
            lambda: __import__("robot").version.VERSION),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "tesseract_version": _version_of(
            lambda: __import__("pytesseract").get_tesseract_version()),
    }
    temp = manifest_path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, default=_json_safe)
    os.replace(temp, manifest_path)


def _json_safe(value: Any) -> Any:
    """Fallback serializer for values json cannot encode natively."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):  # numpy scalars
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


class ComparisonResultWriter:
    """Collects per-page data during one comparison and writes the sidecar."""

    def __init__(
        self,
        output_directory,
        keyword: str,
        library: str,
        pabot_index: Optional[str] = None,
    ):
        self.output_directory = Path(output_directory)
        self.keyword = keyword
        self.library = library
        uid = str(uuid.uuid1())
        if pabot_index is not None:
            uid = f"{pabot_index}-{uid}"
        self.uid = uid
        self.results_dir = self.output_directory / RESULTS_DIR_NAME
        self.image_dir = self.results_dir / self.uid
        self.started = datetime.now().isoformat(timespec="seconds")
        self._t0 = time.monotonic()
        self.pages: List[Dict[str, Any]] = []
        # original URLs of inputs the library downloaded before comparing
        self.source_urls: Dict[str, Optional[str]] = {}

    def set_source_urls(self, reference: Any = None, candidate: Any = None) -> None:
        """Remember the URLs of downloaded inputs for the document descriptors."""
        from DocTest.Downloader import is_url

        self.source_urls = {
            "reference": str(reference) if reference is not None and is_url(str(reference)) else None,
            "candidate": str(candidate) if candidate is not None and is_url(str(candidate)) else None,
        }

    def _descriptor(self, role: str, descriptor: Dict[str, Any]) -> Dict[str, Any]:
        """Complete a descriptor: drop a missing path, add the detected format
        and the source URL of a downloaded input."""
        completed = {key: value for key, value in descriptor.items() if not (key == "path" and value is None)}
        if "path" in completed and "format" not in completed:
            detected = document_format(completed["path"])
            if detected:
                completed["format"] = detected
        url = self.source_urls.get(role)
        if url and "url" not in completed:
            completed["url"] = url
        return completed

    def save_page_image(self, image, page_number, kind: str) -> Optional[str]:
        """Save a page rendering as lossless PNG.

        Returns the path relative to the output directory, or None if the
        image could not be written.
        """
        if image is None:
            return None
        self.image_dir.mkdir(parents=True, exist_ok=True)
        rel = Path(RESULTS_DIR_NAME) / self.uid / f"page_{page_number}_{kind}.png"
        if image_io.imwrite(self.output_directory / rel, image):
            return rel.as_posix()
        return None

    def save_candidate_with_diff(self, clean_candidate, rectangles, page_number):
        """Draw diff-region outlines on the clean candidate and save it plus
        a small thumbnail. Returns {kind: relative path} for both."""
        if clean_candidate is None:
            return {}
        highlighted = clean_candidate.copy()
        for rect in rectangles or []:
            cv2.rectangle(
                highlighted,
                (int(rect["x"]), int(rect["y"])),
                (int(rect["x"]) + int(rect["width"]),
                 int(rect["y"]) + int(rect["height"])),
                (0, 0, 255),
                2,
            )
        images = {}
        rel = self.save_page_image(highlighted, page_number, "candidate_with_diff")
        if rel:
            images["candidate_with_diff"] = rel
        images.update(self.save_thumbnail(highlighted, page_number))
        return images

    def save_thumbnail(self, image, page_number) -> Dict[str, str]:
        """Save a small ``thumb`` PNG of ``image``; returns ``{"thumb": path}``."""
        if image is None:
            return {}
        height, width = image.shape[:2]
        if width > THUMB_WIDTH:
            thumb = cv2.resize(
                image,
                (THUMB_WIDTH, max(1, int(height * THUMB_WIDTH / width))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            thumb = image
        rel = self.save_page_image(thumb, page_number, "thumb")
        return {"thumb": rel} if rel else {}

    def discard(self) -> None:
        """Remove this writer's sidecar and renderings (a superseded attempt)."""
        import shutil

        sidecar = self.results_dir / f"{self.uid}.json"
        if sidecar.is_file():
            sidecar.unlink()
        if self.image_dir.is_dir() and self.image_dir.parent == self.results_dir:
            shutil.rmtree(self.image_dir, ignore_errors=True)

    def add_page(
        self,
        page_number,
        status: str,
        score: Optional[float] = None,
        threshold: Optional[float] = None,
        diff_regions: Optional[List[Dict[str, int]]] = None,
        images: Optional[Dict[str, str]] = None,
        notes: Optional[List[str]] = None,
        resolved_masks: Optional[List[Dict[str, int]]] = None,
        regions_text: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.pages.append(
            {
                "page": int(page_number) if str(page_number).isdigit() else page_number,
                "status": status,
                "score": score,
                "threshold": threshold,
                "diff_regions": diff_regions or [],
                "images": images or {},
                "notes": notes or [],
                "resolved_masks": resolved_masks or [],
                "regions_text": regions_text or [],
            }
        )

    def write(
        self,
        status: str,
        reference: Dict[str, Any],
        candidate: Dict[str, Any],
        settings: Dict[str, Any],
        masks: Optional[Dict[str, Any]] = None,
        llm: Optional[Dict[str, Any]] = None,
        notes: Optional[List[str]] = None,
        facets: Optional[List[Dict[str, Any]]] = None,
        name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Write the sidecar JSON and return its path relative to OUTPUT_DIR."""
        ensure_run_manifest(self.output_directory)
        result = {
            "schema_version": SCHEMA_VERSION,
            "keyword": self.keyword,
            "library": self.library,
            "name": name,
            "context": context,
            "status": status,
            "reference": self._descriptor("reference", reference),
            "candidate": self._descriptor("candidate", candidate),
            "settings": settings,
            "masks": masks or {},
            "pages": self.pages,
            "llm": llm,
            "notes": notes or [],
            "facets": facets or [],
            "timing": {
                "started": self.started,
                "elapsed_ms": int((time.monotonic() - self._t0) * 1000),
            },
        }
        self.results_dir.mkdir(parents=True, exist_ok=True)
        path = self.results_dir / f"{self.uid}.json"
        with open(path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, default=_json_safe)
        return (Path(RESULTS_DIR_NAME) / f"{self.uid}.json").as_posix()
