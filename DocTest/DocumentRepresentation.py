import os
import cv2
import pytesseract
import numpy as np
import logging
import re
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Literal, Iterator
from concurrent.futures import ThreadPoolExecutor
from pytesseract import Output
from DocTest.IgnoreAreaManager import IgnoreAreaManager
from DocTest.MaskValidation import mask_applies_to_page, validate_ignore_areas
from DocTest import image_io
from DocTest.ssim import structural_similarity
from DocTest.PdfStructureModels import (
    DocumentStructure,
    PageStructure,
    StructureExtractionConfig,
    build_page_structure,
)
from DocTest.config import DEFAULT_DPI, OCR_ENGINE_DEFAULT, DEFAULT_CONFIDENCE, MINIMUM_OCR_RESOLUTION, ADD_PIXELS_TO_IGNORE_AREA, TESSERACT_CONFIG
import tempfile
import shutil
import subprocess
import time
from DocTest.PrintJobParsing import (
    PclXlError,
    find_ghostpcl,
    find_ghostscript,
    pclxl_resident_fonts,
    read_pcl_pages,
    renderer_version,
)

logger = logging.getLogger(__name__)


def page_count_mismatch_message(reference_pages: int, candidate_pages: int) -> str:
    return (
        "Documents have different number of pages: "
        f"reference {reference_pages}, candidate {candidate_pages}."
    )


def require_pages(document: "DocumentRepresentation", role: str) -> None:
    """Fail the comparison when ``document`` has no pages (issue #161).

    A document without pages compares nothing, so it would otherwise pass.
    """
    if not document.page_count:
        raise AssertionError(
            f"The {role} document {document.file_path} has no pages; it cannot be compared."
        )

# Constants


_PDF_TEXT_UNSET = object()


def _ssim_data_range(image: np.ndarray) -> float:
    """SSIM data range of an integer image: the full range of its dtype (255 for uint8)."""
    info = np.iinfo(image.dtype)
    return float(info.max - info.min)


# SSIM's default window; smaller images and blocks use the largest odd
# window that fits. Below 3 px there is no structure to measure (#186).
SSIM_WINDOW = 7
SSIM_MIN_WINDOW = 3


def _ssim_window(min_side: int) -> Optional[int]:
    """Odd SSIM window for a side length, or None when the side is under 3 px."""
    if min_side >= SSIM_WINDOW:
        return SSIM_WINDOW
    window = min_side if min_side % 2 else min_side - 1
    return window if window >= SSIM_MIN_WINDOW else None


def _pixel_similarity(gray_a: np.ndarray, gray_b: np.ndarray) -> Tuple[float, np.ndarray]:
    """Score and map for images too thin for SSIM: 1 - normalized abs. difference."""
    similarity = 1.0 - cv2.absdiff(gray_a, gray_b).astype(np.float64) / 255.0
    return float(similarity.min()), similarity


class Page:
    def __init__(self, image: np.ndarray, page_number: int, dpi: int = DEFAULT_DPI):
        self.page_number = page_number
        self.image = image  # Image as NumPy array (OpenCV format)
        self.dpi = dpi
        self.ocr_text_data: Optional[Dict] = None
        # The expensive PDF text representations are extracted lazily on
        # first access (see the pdf_text_* properties). `pdf_text_words`
        # stays eager: it is cheap and used on the common compare path.
        self._pdf_text_data = _PDF_TEXT_UNSET
        self._pdf_text_dict = _PDF_TEXT_UNSET
        self._pdf_text_blocks = _PDF_TEXT_UNSET
        # (source PDF path, 0-based page index) for on-demand extraction;
        # None for non-PDF pages.
        self._pdf_text_source: Optional[Tuple[str, int]] = None
        self.pdf_text_words: Optional[Dict] = None
        self.text: str = ""
        self.barcodes: List[Dict] = []
        self.ocr_performed = False
        self.pixel_ignore_areas = []
        self.image_rescaled_for_ocr = False
        self._structure_cache: Dict[StructureExtractionConfig, PageStructure] = {}
        self.is_pdf = False
        self.ocr_tokens: List[str] = []
        self.rotation: float = 0.0
        self.mediabox: Optional[Tuple[float, float, float, float]] = None
        self.fonts: List = []
        self.images: List = []
        self.signatures: List = []
        self._pdf_ignore_rectangles: List[Tuple[float, float, float, float]] = []

    def _extract_pdf_text(self, fmt: str):
        """Extract a text representation on demand from the source PDF.

        The rendering loaders close their PyMuPDF document deterministically,
        so late access re-opens the document by path. This only happens on
        text-consuming paths (masks, text checks), never on plain pixel
        comparisons.
        """
        if self._pdf_text_source is None:
            return None
        import pymupdf
        path, index = self._pdf_text_source
        with pymupdf.open(path) as doc:
            return doc.load_page(index).get_text(fmt, sort=True)

    @property
    def pdf_text_data(self):
        if self._pdf_text_data is _PDF_TEXT_UNSET:
            self._pdf_text_data = self._extract_pdf_text("text")
        return self._pdf_text_data

    @pdf_text_data.setter
    def pdf_text_data(self, value):
        self._pdf_text_data = value

    @property
    def pdf_text_dict(self):
        if self._pdf_text_dict is _PDF_TEXT_UNSET:
            self._pdf_text_dict = self._filter_pdf_dict(self._extract_pdf_text("dict"))
        return self._pdf_text_dict

    @pdf_text_dict.setter
    def pdf_text_dict(self, value):
        self._pdf_text_dict = value

    @property
    def pdf_text_blocks(self):
        if self._pdf_text_blocks is _PDF_TEXT_UNSET:
            self._pdf_text_blocks = self._filter_pdf_blocks(self._extract_pdf_text("blocks"))
        return self._pdf_text_blocks

    @pdf_text_blocks.setter
    def pdf_text_blocks(self, value):
        self._pdf_text_blocks = value

    def release_resources(self):
        """Release heavy in-memory artifacts to assist streaming workflows."""
        self.image = None
        self.ocr_text_data = None
        self.pdf_text_data = None
        self.pdf_text_dict = None
        self.pdf_text_blocks = None
        self.pdf_text_words = None
        self.text = ""
        self.barcodes = []
        self.pixel_ignore_areas = []
        self._structure_cache.clear()
        self.ocr_tokens = []
        self._pdf_ignore_rectangles = []

    def apply_ocr(self, ocr_engine: str = OCR_ENGINE_DEFAULT, tesseract_config: str = TESSERACT_CONFIG, confidence: int = DEFAULT_CONFIDENCE):
        """Perform OCR on the page image."""
        # re-scale the image to a standard resolution for OCR if needed
        self.image_rescaled_for_ocr = False
        original_image = None
        target_height, target_width = self.image.shape[:2]
        scale_factor = 1.0
        if self.dpi < MINIMUM_OCR_RESOLUTION:
            # Rescale the image to a higher resolution for better OCR results
            scale_factor = MINIMUM_OCR_RESOLUTION / self.dpi
            if self.image.shape[0] * scale_factor < 32767 and self.image.shape[1] * scale_factor < 32767:
                original_image = self.image.copy()
                target_height, target_width = self.image.shape[:2]
                self.image = cv2.resize(
                    self.image,
                    (0, 0),
                    fx=scale_factor,
                    fy=scale_factor,
                    interpolation=cv2.INTER_CUBIC,
                )
                self.image_rescaled_for_ocr = True
        if ocr_engine == "tesseract":
            config = tesseract_config
            gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            thresholded_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            self.ocr_text_data = pytesseract.image_to_data(thresholded_image, config=config, output_type=Output.DICT)
            self._normalize_ocr_coordinates(scale_factor if self.image_rescaled_for_ocr else 1.0, target_height, target_width)
            self.ocr_performed = True
        elif ocr_engine == "east":
            from DocTest.Ocr import EastTextExtractor
            self.east_text_extractor = EastTextExtractor()
            text = self.east_text_extractor.get_image_text(
                self.image,
                scale_back=scale_factor if self.image_rescaled_for_ocr else 1.0,
                target_size=(target_height, target_width),
            )
            self.ocr_text_data = text
            self._normalize_ocr_coordinates(scale_factor if self.image_rescaled_for_ocr else 1.0, target_height, target_width)
            self._refine_east_tokens(original_image if original_image is not None else self.image)
            self.ocr_performed = True
        if self.image_rescaled_for_ocr and original_image is not None:
            self.image = original_image
            self.image_rescaled_for_ocr = False

    def apply_pixel_masks_to_pdf_text(self):
        """Remove PDF text artifacts that intersect ignore rectangles."""
        if not self.pixel_ignore_areas:
            return

        pdf_rects: List[Tuple[float, float, float, float]] = []
        scale = 72.0 / max(self.dpi, 1)
        for area in self.pixel_ignore_areas:
            x0 = area['x'] * scale
            y0 = area['y'] * scale
            x1 = (area['x'] + area['width']) * scale
            y1 = (area['y'] + area['height']) * scale
            pdf_rects.append((x0, y0, x1, y1))

        if not pdf_rects:
            return

        self._pdf_ignore_rectangles = pdf_rects

        # Filter only representations that are already materialized;
        # the lazy getters apply the same filter on late extraction.
        if self.pdf_text_words:
            filtered_words = []
            for word in self.pdf_text_words:
                bbox = (word[0], word[1], word[2], word[3])
                if self._intersects_ignore_rects(bbox):
                    continue
                filtered_words.append(word)
            self.pdf_text_words = filtered_words

        if self._pdf_text_dict is not _PDF_TEXT_UNSET:
            self._pdf_text_dict = self._filter_pdf_dict(self._pdf_text_dict)
        if self._pdf_text_blocks is not _PDF_TEXT_UNSET:
            self._pdf_text_blocks = self._filter_pdf_blocks(self._pdf_text_blocks)

        self._structure_cache.clear()

    def _intersects_ignore_rects(self, bbox: Tuple[float, float, float, float]) -> bool:
        for rx0, ry0, rx1, ry1 in self._pdf_ignore_rectangles:
            if not (bbox[2] <= rx0 or rx1 <= bbox[0] or bbox[3] <= ry0 or ry1 <= bbox[1]):
                return True
        return False

    def _filter_pdf_dict(self, text_dict):
        if not (self._pdf_ignore_rectangles and text_dict and text_dict.get('blocks')):
            return text_dict
        filtered_blocks = []
        for block in text_dict.get('blocks', []):
            if block.get('type') != 0:
                filtered_blocks.append(block)
                continue
            new_lines = []
            for line in block.get('lines', []):
                new_spans = []
                for span in line.get('spans', []):
                    bbox = tuple(span.get('bbox', (0.0, 0.0, 0.0, 0.0)))
                    if self._intersects_ignore_rects(bbox):
                        continue
                    new_spans.append(span)
                if new_spans:
                    line['spans'] = new_spans
                    new_lines.append(line)
            if new_lines:
                block['lines'] = new_lines
                filtered_blocks.append(block)
        text_dict['blocks'] = filtered_blocks
        return text_dict

    def _filter_pdf_blocks(self, text_blocks):
        if not (self._pdf_ignore_rectangles and text_blocks):
            return text_blocks
        filtered_text_blocks = []
        for block in text_blocks:
            bbox = None
            if isinstance(block, (list, tuple)) and len(block) > 1 and isinstance(block[1], (list, tuple)):
                bbox = tuple(block[1])
            if bbox and self._intersects_ignore_rects(bbox):
                continue
            filtered_text_blocks.append(block)
        return filtered_text_blocks

    def get_area(self, area: Dict):
        """Gets the area of the image specified by the coordinates."""
        x, y, w, h = area['x'], area['y'], area['width'], area['height']
        return self.image[y:y+h, x:x+w]

    def rescale_image_for_ocr(self):
        pass

    def get_text_content(self):
        """Return the OCR text content."""
        return self.ocr_text_data['text'] if self.ocr_text_data else ""

    def get_pdf_structure(self, config: Optional[StructureExtractionConfig] = None) -> PageStructure:
        """Build or fetch a cached structural representation for this page."""
        config = config or StructureExtractionConfig()
        cached = self._structure_cache.get(config)
        if cached:
            return cached
        structure = build_page_structure(
            page_number=self.page_number,
            pdf_dict=self.pdf_text_dict,
            config=config,
            dpi=self.dpi,
            image_shape=self.image.shape,
        )
        self._structure_cache[config] = structure
        return structure

    def _normalize_ocr_coordinates(self, scale_factor: float, target_height: int, target_width: int):
        """Bring OCR bounding boxes back to the original image scale and clamp them."""
        if not self.ocr_text_data:
            return

        lefts = self.ocr_text_data.get('left') or []
        tops = self.ocr_text_data.get('top') or []
        widths = self.ocr_text_data.get('width') or []
        heights = self.ocr_text_data.get('height') or []

        if not (lefts and tops and widths and heights):
            return

        for idx in range(len(lefts)):
            left = self._coerce_to_float(lefts[idx])
            top = self._coerce_to_float(tops[idx])
            width = self._coerce_to_float(widths[idx])
            height = self._coerce_to_float(heights[idx])

            if scale_factor not in (0, 1):
                left /= scale_factor
                top /= scale_factor
                width /= scale_factor
                height /= scale_factor

            left = max(0, min(target_width - 1, int(round(left))))
            top = max(0, min(target_height - 1, int(round(top))))
            width = max(0, min(target_width - left, int(round(width))))
            height = max(0, min(target_height - top, int(round(height))))

            lefts[idx] = left
            tops[idx] = top
            widths[idx] = width
            heights[idx] = height

    @staticmethod
    def _coerce_to_float(value: Union[str, int, float]) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _normalized_ocr_tokens(self) -> List[str]:
        if self.ocr_tokens:
            return [token for token in self.ocr_tokens if token]

        if not self.ocr_text_data:
            return []
        tokens = []
        for token in self.ocr_text_data.get('text', []):
            normalized = self._normalize_token(token)
            if normalized:
                tokens.append(normalized)
        return tokens

    def _normalize_token(self, token: Optional[str]) -> str:
        if not token:
            return ""
        token = token.strip()
        if not token:
            return ""
        token = token.translate(str.maketrans({
            "»": "",
            "«": "",
            "“": "",
            "”": "",
            "„": "",
            "’": "",
            "‘": "",
        }))
        token = token.strip().strip(".,;:!\"'`")
        if not token:
            return ""
        token = re.sub(r"\s+", " ", token)

        return token

    def _refine_east_tokens(self, base_image: np.ndarray):
        if not self.ocr_text_data:
            self.ocr_tokens = []
            return

        lefts = self.ocr_text_data.get('left') or []
        tops = self.ocr_text_data.get('top') or []
        widths = self.ocr_text_data.get('width') or []
        heights = self.ocr_text_data.get('height') or []
        raw_texts = self.ocr_text_data.get('text') or []
        confidences = self.ocr_text_data.get('conf') or []

        def text_score(text: str) -> float:
            if not text:
                return 0.0
            alnum = sum(ch.isalnum() for ch in text)
            return alnum / len(text)

        def iou(a: Dict[str, Union[int, str]], b: Dict[str, Union[int, str]]) -> float:
            ax1, ay1 = a['left'], a['top']
            ax2, ay2 = ax1 + a['width'], ay1 + a['height']
            bx1, by1 = b['left'], b['top']
            bx2, by2 = bx1 + b['width'], by1 + b['height']

            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)

            if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
                return 0.0

            inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            area_a = (ax2 - ax1) * (ay2 - ay1)
            area_b = (bx2 - bx1) * (by2 - by1)
            union = area_a + area_b - inter
            if union <= 0:
                return 0.0
            return inter / union

        entries: List[Dict[str, Union[int, str]]] = []

        def add_entry(entry: Dict[str, Union[int, str]]):
            for existing in entries:
                if iou(entry, existing) > 0.3:
                    if text_score(entry['text']) > text_score(existing['text']):
                        existing.update(entry)
                    return
            entries.append(entry)

        for raw_text, left, top, width, height, conf in zip(
            raw_texts, lefts, tops, widths, heights, confidences, strict=False
        ):
            normalized_raw = self._normalize_token(raw_text)

            try:
                conf_value = float(conf)
            except (TypeError, ValueError):
                conf_value = 0.0

            refined_text_normalized = ""
            if width > 0 and height > 0:
                roi = base_image[top:top+height, left:left+width]
                if roi.size > 0:
                    scale_factor = 3 if min(roi.shape[0], roi.shape[1]) < 80 else 1
                    if scale_factor > 1:
                        roi = cv2.resize(
                            roi,
                            None,
                            fx=scale_factor,
                            fy=scale_factor,
                            interpolation=cv2.INTER_CUBIC,
                        )
                    refined_text = pytesseract.image_to_string(
                        roi, config='--oem 1 --psm 7 -l eng'
                    ).strip()
                    refined_text_normalized = self._normalize_token(refined_text)

            if normalized_raw:
                final_text = normalized_raw
                if refined_text_normalized:
                    score_raw = text_score(normalized_raw)
                    score_refined = text_score(refined_text_normalized)
                    digits_raw = sum(ch.isdigit() for ch in normalized_raw)
                    digits_refined = sum(ch.isdigit() for ch in refined_text_normalized)

                    use_refined = False
                    if digits_raw == 0:
                        if score_refined > score_raw or (
                            score_refined == score_raw
                            and len(refined_text_normalized) > len(normalized_raw)
                        ):
                            use_refined = True
                    else:
                        if digits_refined == digits_raw and score_refined > score_raw + 0.1:
                            use_refined = True

                    if use_refined:
                        final_text = refined_text_normalized

                add_entry(
                    {
                        'left': left,
                        'top': top,
                        'width': width,
                        'height': height,
                        'text': final_text,
                    }
                )
            elif refined_text_normalized and conf_value <= DEFAULT_CONFIDENCE:
                add_entry(
                    {
                        'left': left,
                        'top': top,
                        'width': width,
                        'height': height,
                        'text': refined_text_normalized,
                    }
                )

        entries.sort(key=lambda e: (e['top'], e['left']))
        self.ocr_tokens = [entry['text'] for entry in entries]

    def get_image_with_ignore_areas(self):
        """Return the image with ignore areas highlighted."""
        image_with_ignore_areas = self.image.copy()
        for ignore_area in self.pixel_ignore_areas:
            x, y, w, h = ignore_area.get('x'), ignore_area.get('y'), ignore_area.get('width'), ignore_area.get('height')
            # Add ADD_PIXELS_TO_IGNORE_AREA to the ignore area dimensions
            # Ensure that the ignore area is within the image bounds

            x -= ADD_PIXELS_TO_IGNORE_AREA
            y -= ADD_PIXELS_TO_IGNORE_AREA
            w += 2 * ADD_PIXELS_TO_IGNORE_AREA
            h += 2 * ADD_PIXELS_TO_IGNORE_AREA

            x = max(0, x)
            y = max(0, y)
            w = min(w, image_with_ignore_areas.shape[1] - x)
            h = min(h, image_with_ignore_areas.shape[0] - y)

            # Draw a filled blue rectangle to cover the ignore area
            cv2.rectangle(image_with_ignore_areas, (x, y), (x + w, y + h), (255, 0, 0), -1)
        return image_with_ignore_areas

    def compare_with(self, other_page: 'Page', threshold: float = 0.0, resize: bool = False, block_based_ssim: bool = False, block_size: int = 32, **kwargs):
        """
        Compare this page with another page and return a tuple of (similarity_result, diff_image).
        
        | =Arguments= | =Description= |
        | ``other_page`` | Another Page object to compare against. |
        | ``threshold`` | The SSIM threshold to determine similarity. |
        """
        if self.dpi != other_page.dpi:
            raise ValueError(f"Page DPI mismatch: {self.dpi} vs {other_page.dpi}")        
        
        blur = kwargs.get('blur', False)

        if self.pixel_ignore_areas:
            other_page.pixel_ignore_areas = self.pixel_ignore_areas
            self.image = self.get_image_with_ignore_areas()
            other_page.image = other_page.get_image_with_ignore_areas()
    
        # Quick check: if the images are of different sizes, they are not similar
        if self.image.shape != other_page.image.shape:
            return False, None, None, None, None
        
        # Quick check: if the images are identical, they are similar
        if np.array_equal(self.image, other_page.image):
            return True, None, None, None, None

        # Perform SSIM (Structural Similarity Index) comparison and get the diff image
        gray_self = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        gray_other = cv2.cvtColor(other_page.image, cv2.COLOR_BGR2GRAY)

        if blur:
            kernel_size = int(gray_self.shape[1]/30)
            # must be odd if median
            kernel_size += kernel_size%2-1
            gray_self = cv2.GaussianBlur(gray_self, (kernel_size, kernel_size), 1.5)
            gray_other = cv2.GaussianBlur(gray_other, (kernel_size, kernel_size), 1.5)

        window = _ssim_window(min(gray_self.shape[:2]))
        if window is None:
            score, diff = _pixel_similarity(gray_self, gray_other)
        else:
            score, diff = structural_similarity(
                gray_self,
                gray_other,
                win_size=window,
                full=True,
                data_range=_ssim_data_range(gray_self),
            )

        diff = (diff * 255).astype("uint8")

        thresh = cv2.threshold(diff, 0, 255,
                                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        absolute_diff = cv2.absdiff(gray_self, gray_other)

        if block_based_ssim:
            block_based_ssim_result, block_based_ssim_score = self.block_based_ssim_comparison(other_page.image, threshold=threshold, block_size=block_size)            
            if not block_based_ssim_result:
                # Clamp negative block scores so the reported difference
                # score stays within [0, 1] for downstream consumers.
                return False, diff, thresh, absolute_diff, 1.0 - max(block_based_ssim_score, 0.0)
        # Return a tuple: whether the pages are similar, and the difference image
        return score >= (1.0 - threshold), diff, thresh, absolute_diff, 1.0 - score


    def block_based_ssim_comparison(self, other_image, threshold: float = 0.0, block_size: int = 32) -> Tuple[bool, float]:
        """
        Perform a block-based SSIM comparison between this page's image and another image,
        including partial blocks at the edges.

        :param other_image: The image of the other Page to compare against.
        :param threshold: The minimum SSIM score for a block to be considered similar.
        :param block_size: The size of the blocks for block-based SSIM.
        :return: 
            - A tuple of (similarity_result, lowest_score) 
            where similarity_result is a boolean indicating whether the pages are similar
            - lowest_score is the lowest SSIM score found in any block
        """

        # Dimensions of the reference image
        height, width = self.image.shape[:2]

        # Initialize the lowest score to 1.0 (maximum SSIM)
        lowest_score = 1.0

        # Go row by row in increments of `block_size`
        for y in range(0, height, block_size):
            # Figure out how tall this block really should be (including partial blocks)
            block_height = min(block_size, height - y)

            # Go column by column in increments of `block_size`
            for x in range(0, width, block_size):
                # Figure out how wide this block really should be
                block_width = min(block_size, width - x)

                # Extract block from reference and candidate images
                block_ref = self.image[y:y+block_height, x:x+block_width]
                block_cand = other_image[y:y+block_height, x:x+block_width]

                if np.array_equal(block_ref, block_cand):
                    continue

                # A partial edge block thinner than the smallest SSIM window
                # is scored on a window reaching back into its neighbour (#186).
                y0 = max(0, y + block_height - SSIM_WINDOW) if block_height < SSIM_MIN_WINDOW else y
                x0 = max(0, x + block_width - SSIM_WINDOW) if block_width < SSIM_MIN_WINDOW else x
                block_ref_gray = cv2.cvtColor(
                    self.image[y0:y+block_height, x0:x+block_width], cv2.COLOR_BGR2GRAY
                )
                block_cand_gray = cv2.cvtColor(
                    other_image[y0:y+block_height, x0:x+block_width], cv2.COLOR_BGR2GRAY
                )

                window = _ssim_window(min(block_ref_gray.shape[:2]))
                if window is None:
                    # the image itself is thinner than 3 px
                    block_score, _ = _pixel_similarity(block_ref_gray, block_cand_gray)
                else:
                    block_score = structural_similarity(
                        block_ref_gray,
                        block_cand_gray,
                        win_size=window,
                        data_range=_ssim_data_range(block_ref_gray),
                    )

                # Track the lowest block SSIM. SSIM ranges over [-1, 1];
                # keep negative scores (anti-correlated blocks) so inverted
                # content is detected as different.
                lowest_score = min(lowest_score, block_score)

                # If any block's SSIM falls below (1.0 - threshold), return immediately
                if lowest_score < (1.0 - threshold):
                    return False, lowest_score

        # If we reach here, all blocks (including partials) are above the threshold
        return True, lowest_score

    def identify_barcodes(self):
        """Detect and store barcodes for this page."""
        self.identify_barcodes_with_zbar()
        self.identify_datamatrices()

    def identify_barcodes_with_zbar(self):
        try:
            from pyzbar import pyzbar
        except ImportError:
            logging.debug('Failed to import pyzbar', exc_info=True)
            return
        barcodes = pyzbar.decode(self.image)
        #Add barcode as placehoder
        for barcode in barcodes:
            logging.debug(barcode)
            x = barcode.rect.left
            y = barcode.rect.top
            h = barcode.rect.height
            w = barcode.rect.width
            code_type = getattr(barcode, "type", "").upper()
            if code_type in {"I25", "CODE39"}:
                w += 1
            value = barcode.data.decode("utf-8")
            self.barcodes.append({"x":x, "y":y, "height":h, "width":w, "value":value})
            self.pixel_ignore_areas.append({"x": x, "y": y, "height": h, "width": w})

    def identify_datamatrices(self):
        try:
            from pylibdmtx import pylibdmtx
        except ImportError:
            logging.debug('Failed to import pylibdmtx', exc_info=True)
            return
        logging.debug("Identify datamatrices")
        image_height = self.image.shape[0]
        try:
            barcodes = pylibdmtx.decode(self.image, timeout=5000)
        except Exception:
            logging.debug("pylibdmtx could not be loaded",exc_info=True)
            return
        #Add barcode as placehoder
        for barcode in barcodes:
            logger.debug("Detected barcode: %s", barcode)
            x = barcode.rect.left
            y = image_height - barcode.rect.top - barcode.rect.height
            h = barcode.rect.height
            w = barcode.rect.width
            if getattr(self, "is_pdf", False):
                h += 1
                w += 1
            value = barcode.data.decode("utf-8")
            self.barcodes.append({"x":x, "y":y, "height":h, "width":w, "value":value})
            self.pixel_ignore_areas.append({"x": x, "y": y, "height": h, "width": w})

    def _process_ignore_area(self, ignore_area: Dict):
        """Process each ignore area based on its type and convert it into pixel-based coordinates."""
        # a mask scoped to another page does not apply here, whatever its type (#162)
        if not mask_applies_to_page(ignore_area, self.page_number):
            return
        ignore_area_type = ignore_area.get('type')
        
        if ignore_area_type in ['pattern', 'line_pattern', 'word_pattern']:
            self._process_pattern_ignore_area(ignore_area)
        elif ignore_area_type == 'coordinates':
            self._process_coordinates_ignore_area(ignore_area)
        elif ignore_area_type == 'area':
            self._process_area_ignore_area(ignore_area)

    def _process_pattern_ignore_area_from_ocr(self, ignore_area: Dict):
        """Handle pattern-based ignore areas by searching the OCR text for text patterns.

        Matching levels mirror the PDF text path:

        - ``word_pattern``: individual OCR tokens
        - ``line_pattern``: whole OCR lines (anchored match on the joined line)
        - ``pattern``: individual tokens; when the pattern contains
          whitespace (phrases like ``Robot Framework`` cannot match a single
          token) it is searched anywhere inside each line and only the words
          covered by the match span are masked — wrap the phrase in ``.*``
          to mask the entire line instead.
        """
        import re
        pattern = ignore_area.get('pattern')
        pattern_type = ignore_area.get('type') or 'pattern'
        xoffset = int(float(ignore_area.get('xoffset', 0)))
        yoffset = int(float(ignore_area.get('yoffset', 0)))

        def matches(text: str) -> bool:
            # Match the original-case text first (consistent with the PDF text
            # path); keep the legacy uppercased match as fallback so patterns
            # written against uppercase targets continue to work.
            return bool(re.match(pattern, text) or re.match(pattern, text.upper()))

        def add_area(x, y, w, h):
            self.pixel_ignore_areas.append({
                "x": int(x) - xoffset,
                "y": int(y) - yoffset,
                "width": int(w) + 2 * xoffset,
                "height": int(h) + 2 * yoffset,
            })

        has_line_info = all(
            key in self.ocr_text_data for key in ('block_num', 'par_num', 'line_num')
        )
        word_level = pattern_type in ('pattern', 'word_pattern')
        line_level = has_line_info and (
            pattern_type == 'line_pattern'
            or (pattern_type == 'pattern' and re.search(r'\s|\\s', pattern or ''))
        )
        if pattern_type == 'line_pattern' and not has_line_info:
            # e.g. EAST engine output has no line structure — fall back to words
            word_level = True

        n_boxes = len(self.ocr_text_data['text'])

        if word_level:
            for j in range(n_boxes):
                normalized_text = self._normalize_token(self.ocr_text_data['text'][j])
                if not normalized_text or not matches(normalized_text):
                    continue
                add_area(
                    self.ocr_text_data['left'][j],
                    self.ocr_text_data['top'][j],
                    self.ocr_text_data['width'][j],
                    self.ocr_text_data['height'][j],
                )

        if line_level:
            def add_union_area(token_indices):
                x1 = min(self.ocr_text_data['left'][j] for j in token_indices)
                y1 = min(self.ocr_text_data['top'][j] for j in token_indices)
                x2 = max(
                    self.ocr_text_data['left'][j] + self.ocr_text_data['width'][j]
                    for j in token_indices
                )
                y2 = max(
                    self.ocr_text_data['top'][j] + self.ocr_text_data['height'][j]
                    for j in token_indices
                )
                add_area(x1, y1, x2 - x1, y2 - y1)

            lines: Dict[tuple, list] = {}
            for j in range(n_boxes):
                normalized_text = self._normalize_token(self.ocr_text_data['text'][j])
                if not normalized_text:
                    continue
                key = (
                    self.ocr_text_data['block_num'][j],
                    self.ocr_text_data['par_num'][j],
                    self.ocr_text_data['line_num'][j],
                )
                lines.setdefault(key, []).append(j)
            for indices in lines.values():
                tokens = [
                    self._normalize_token(self.ocr_text_data['text'][j]) for j in indices
                ]
                line_text = " ".join(tokens)

                if pattern_type == 'line_pattern':
                    if matches(line_text):
                        add_union_area(indices)
                    continue

                # type 'pattern' with whitespace: search the phrase anywhere
                # in the line and mask only the words the match span covers
                spans = [
                    m.span() for m in re.finditer(pattern, line_text) if m.end() > m.start()  # NOSONAR: patterns are test-author-supplied mask definitions, validated with re.compile at API boundaries
                ]
                if not spans:
                    # legacy fallback: patterns written against uppercase text
                    spans = [
                        m.span()
                        for m in re.finditer(pattern, line_text, re.IGNORECASE)  # NOSONAR: same test-author-supplied pattern as above
                        if m.end() > m.start()
                    ]
                if not spans:
                    continue
                offsets = []
                position = 0
                for token in tokens:
                    offsets.append((position, position + len(token)))
                    position += len(token) + 1
                for start, end in spans:
                    covered = [
                        j for j, (token_start, token_end) in zip(indices, offsets, strict=False)
                        if token_start < end and token_end > start
                    ]
                    if covered:
                        add_union_area(covered)

    def _process_pattern_ignore_area_from_pdf(self, ignore_area: Dict):
        import re
        pattern_type = ignore_area.get('type') or ignore_area.get('pattern_type')
        pattern = ignore_area.get('pattern')
        xoffset = int(float(ignore_area.get('xoffset', 0)))
        yoffset = int(float(ignore_area.get('yoffset', 0)))
        search_pattern = re.compile(pattern)
        if pattern_type == "word_pattern":
            if self.pdf_text_words:
                for word in self.pdf_text_words:
                    if search_pattern.match(word[4]):
                        x0, y0, x1, y1 = word[:4]
                        x = x0 * self.dpi / 72
                        y = y0 * self.dpi / 72
                        w = (x1 - x0) * self.dpi / 72
                        h = (y1 - y0) * self.dpi / 72
                        text_mask = {"x": int(x) - xoffset, "y": int(y) - yoffset, "width": int(w) + 2 * xoffset, "height": int(h) + 2 * yoffset}
                        self.pixel_ignore_areas.append(text_mask)
        else:
            if self.pdf_text_dict:
                for block in self.pdf_text_dict['blocks']:
                    if block['type'] == 0:
                        for line in block['lines']:
                            if len(line['spans']) != 0 and search_pattern.match(line['spans'][0]['text']):
                                (x, y, w, h) = (line['bbox'][0]*self.dpi/72, line['bbox'][1]*self.dpi/72,(line['bbox'][2]-line['bbox'][0])*self.dpi/72, (line['bbox'][3]-line['bbox'][1])*self.dpi/72)
                                text_mask = {"x": int(x) - xoffset, "y": int(y) - yoffset, "width": int(w) + 2 * xoffset, "height": int(h) + 2 * yoffset}
                                self.pixel_ignore_areas.append(text_mask)


    def _process_pattern_ignore_area(self, ignore_area: Dict):
        """Handle pattern-based ignore areas by searching the page for text patterns."""
        # import re
        # pattern = ignore_area.get('pattern')
        # xoffset = int(float(ignore_area.get('xoffset', 0)))
        # yoffset = int(float(ignore_area.get('yoffset', 0)))

        if self.ocr_performed:
            self._process_pattern_ignore_area_from_ocr(ignore_area)
        elif self.pdf_text_data or self.pdf_text_dict or self.pdf_text_words:
            self._process_pattern_ignore_area_from_pdf(ignore_area)

    def _process_coordinates_ignore_area(self, ignore_area: Dict):
        """Convert coordinate-based ignore areas into pixel-wise ignore areas."""
        unit = ignore_area.get('unit', 'px')
        x, y, w, h = self._convert_to_pixels(ignore_area, unit)
        self.pixel_ignore_areas.append({"x": x, "y": y, "height": h, "width": w})
    
    def _convert_to_pixels(self, area: Dict, unit: str):
        """Convert dimensions from cm, mm, pt, or px to pixel units.

        Conversion is applied to the original (possibly fractional) values
        and rounded only once at the end, so e.g. 25.4 mm at 200 DPI
        resolves to exactly 200 px.
        """
        x, y, w, h = float(area['x']), float(area['y']), float(area['width']), float(area['height'])
        if unit == 'mm':
            constant = self.dpi / 25.4
        elif unit == 'cm':
            constant = self.dpi / 2.54
        elif unit == 'pt':
            constant = self.dpi / 72.0
        else:
            constant = 1.0
        return (
            int(round(x * constant)),
            int(round(y * constant)),
            int(round(w * constant)),
            int(round(h * constant)),
        )
        
    def _process_area_ignore_area(self, ignore_area: Dict):
        """Handle area-based ignore areas (e.g., 'top', 'bottom', 'left', 'right') as percentages."""
        # the page scope is checked in _process_ignore_area
        location = ignore_area.get('location', None)
        percent = float(ignore_area.get('percent', 10))
        x, y, w, h = 0, 0, self.image.shape[1], self.image.shape[0]
        if location == 'top':
            h = int(self.image.shape[0] * percent / 100)
        elif location == 'bottom':
            h = int(self.image.shape[0] * percent / 100)
            y = self.image.shape[0] - h
        elif location == 'left':
            w = int(self.image.shape[1] * percent / 100)
        elif location == 'right':
            w = int(self.image.shape[1] * percent / 100)
            x = self.image.shape[1] - w
        self.pixel_ignore_areas.append({"x": x, "y": y, "width": w, "height": h})

    def _get_text(self, force_ocr: bool = False, ocr_engine: Literal['tesseract', 'east'] = 'tesseract', confidence: int = DEFAULT_CONFIDENCE, tesseract_config: str = TESSERACT_CONFIG, **kwargs):
        """Extract text content from the page image."""
        if force_ocr and not self.ocr_performed:
            self.apply_ocr(ocr_engine=ocr_engine, tesseract_config=tesseract_config)
            return " ".join(self._normalized_ocr_tokens())
        if self.ocr_performed:
            return " ".join(self._normalized_ocr_tokens())
        elif self.pdf_text_words:
            return make_text(self.pdf_text_words).split()
        else:
            self.apply_ocr(ocr_engine=ocr_engine, tesseract_config=tesseract_config)
            return " ".join(self._normalized_ocr_tokens())

    def _get_text_from_area(self, area: Dict, force_ocr: bool = False):
        """Extract text content from a specific area of the page:
        Returns the text content within the specified area.
        An area is defined by a dictionary with keys 'x', 'y', 'width', and 'height'.
        It can also be a tuple with the format (x, y, width, height).
        Units are in pixels by default.
        Optional: Units can be specified as 'mm' or 'cm' via the 'unit' key.
        """
        if force_ocr:
            pdf_text = self._get_text_from_area_using_pdf(area)
            if pdf_text:
                return pdf_text
            return self._get_text_from_area_with_tesseract(area)
        
        try:
            unit = area.get('unit', 'px')
        except (AttributeError, TypeError):
            unit = 'px'
        area_x, area_y, area_w, area_h  = self._convert_to_pixels(area, unit)


        if self.ocr_performed:
            text = ""
            for i, box in enumerate(self.ocr_text_data['text']):
                x, y, w, h = self.ocr_text_data['left'][i], self.ocr_text_data['top'][i], self.ocr_text_data['width'][i], self.ocr_text_data['height'][i]
                if x >= area_x and y >= area_y and x + w <= area_x + area_w and y + h <= area_y + area_h:
                    text += box + " "
            return text.strip()
        
        elif self.pdf_text_words:
            return self._get_text_from_area_using_pdf(area)
        else:
            return self._get_text_from_area_with_tesseract(area)
        
    def _get_text_from_area_using_pdf(self, area: Dict) -> str:
        if not self.pdf_text_words:
            return ""

        area_x, area_y, area_w, area_h = self._convert_to_pixels(area, area.get('unit', 'px'))
        import pymupdf
        pymupdf.TOOLS.set_aa_level(0)
        rect = pymupdf.Rect(
            area_x * 72 / self.dpi,
            area_y * 72 / self.dpi,
            (area_x + area_w) * 72 / self.dpi,
            (area_y + area_h) * 72 / self.dpi,
        )
        diff_area_ref_words = [
            w for w in self.pdf_text_words if pymupdf.Rect(w[:4]).intersects(rect)
        ]
        normalized_words = [self._normalize_token(word[4]) for word in diff_area_ref_words]
        normalized_words = [word for word in normalized_words if word]
        return " ".join(normalized_words)

    def _get_text_from_area_with_tesseract(self, area: Dict):
        """Extract text content from a specific area of the page using Tesseract OCR."""
        x, y, w, h = self._convert_to_pixels(area, area.get('unit', 'px'))
        image = self.image[y:y+h, x:x+w]
        # upscale the image if the resolution is too low for OCR
        if self.dpi < MINIMUM_OCR_RESOLUTION:
            scale_factor = MINIMUM_OCR_RESOLUTION / self.dpi
            image = cv2.resize(image, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thresholded_image = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        # Add a white border around the image to improve OCR accuracy
        thresholded_image = cv2.copyMakeBorder(thresholded_image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        config = '--psm 11 -l eng'
        text = pytesseract.image_to_string(thresholded_image, config=config)
        return text.strip()

    def _compare_text_content_in_area_with(self, other_page: 'Page', area: Dict, force_ocr: bool = False):
        """Compare text content in a specific area of the page with another page.
        Returns True if the text content in the specified area is the same between the two pages.
        Also returns the text content from the area in both pages.
        Area can be defined by a dictionary with keys 'x', 'y', 'width', and 'height'.
        Or it can be a tuple like (124, 337, 287, 121) where the values are in pixels.

        """
        text_self = self._get_text_from_area(area, force_ocr)
        text_other = other_page._get_text_from_area(area, force_ocr)
        return text_self == text_other, text_self, text_other
    
    def _get_area(self, area: Dict):
        """Extract the specified area from the page image.
        Area is a rectangle object from cv2
        """
        x, y, w, h = self._convert_to_pixels(area, area.get('unit', 'px'))
        return self.image[y:y+h, x:x+w]
    
# Renderer output that signals an interpreter error despite exit code 0
RENDER_ERROR_MARKERS = (
    "Unrecoverable error",
    "Warning interpreter exited with error code",
)


def run_print_job_renderer(args: List[str], renderer: str, source) -> str:
    """Run Ghostscript/GhostPCL on a print job and return its output.

    Fails loudly when the renderer cannot start, exits non-zero or reports an
    interpreter error. Counting the produced pages is left to the caller.
    """
    tic = time.perf_counter()
    try:
        result = subprocess.run(args, capture_output=True)
    except OSError as exc:
        raise AssertionError(f"Rendering {source} failed: {renderer} could not be started: {exc}") from exc
    logger.info("Rendered %s with %s %s in %.4f seconds",
                source, renderer, renderer_version(args[0]), time.perf_counter() - tic)
    output = (result.stdout + result.stderr).decode('latin-1', errors='replace').strip()
    if result.returncode != 0:
        code = result.returncode
        shown = f"{code} (0x{code & 0xFFFFFFFF:08X})" if code > 255 or code < 0 else str(code)
        raise AssertionError(
            f"Rendering {source} with {renderer} failed with exit code {shown}. "
            f"Renderer output: {output[-800:] or '(none)'}")
    marker = next((m for m in RENDER_ERROR_MARKERS if m in output), None)
    if marker is not None:
        raise AssertionError(
            f"Rendering {source} with {renderer} reported an interpreter error "
            f"('{marker}').{_resident_font_note(source, output)} Renderer output: {output[-800:]}")
    return output


def _resident_font_note(source, output: str) -> str:
    """Names the printer-resident fonts a PCL XL job selects when GhostPCL fails on an undefined font."""
    if "error code -945" not in output:
        return ""
    try:
        names = pclxl_resident_fonts(Path(source).read_bytes())
    except (OSError, ValueError, PclXlError):
        return ""
    if not names:
        return ""
    return (" The job selects printer font(s) " + ", ".join(f"'{n}'" for n in names)
            + " without downloading them; the renderer does not provide all of them.")


def require_rendered_pages(count: int, renderer: str, source, output: str) -> None:
    if count == 0:
        raise AssertionError(
            f"Rendering {source} with {renderer} produced no pages. "
            f"Renderer output: {output[-800:] or '(none)'}")


def structural_pcl_page_count(path: Path) -> Optional[int]:
    """Pages the PCL command stream prints, or None when it cannot be told."""
    try:
        pages = read_pcl_pages(path.read_bytes())
    except (OSError, ValueError) as exc:
        logger.warning("Page count of %s could not be read from the PCL stream: %s", path, exc)
        return None
    if pages.overlay_macro:
        return None
    return pages.page_count


class DocumentRepresentation:
    def __init__(
        self,
        file_path: str,
        dpi: int = DEFAULT_DPI,
        ocr_engine: Literal['tesseract', 'east'] = OCR_ENGINE_DEFAULT,
        tesseract_config: str = TESSERACT_CONFIG,
        ignore_area_file: Union[str, dict, list] = None,
        ignore_area: Union[str, dict, list] = None,
        force_ocr: bool = False,
        contains_barcodes: bool = False,
        stream_pages: bool = False,
        page_cache_size: int = 2,
        **kwargs,
    ):
        self.file_path = Path(file_path)
        self.dpi = dpi
        self.contains_barcodes = contains_barcodes
        self.pages: List[Page] = []
        self.ocr_engine = ocr_engine
        self.abstract_ignore_areas = []
        self.barcodes = []
        self.path, self.filename= os.path.split(self.file_path)
        self.filename_without_extension, self.extension = os.path.splitext(self.filename)
        self.tmp_directory = tempfile.gettempdir()
        self.ignore_printfactory_envelope=kwargs.get('ignore_printfactory_envelope', False)
        self.printing_papersize=kwargs.get('printing_papersize', 'a4')
        self.stream_pages = bool(stream_pages and self.file_path.suffix.lower() == '.pdf')
        self.page_cache_size = max(1, page_cache_size)
        self._page_cache: 'OrderedDict[int, Page]' = OrderedDict()
        self._pdf_document = None
        self.page_count: int = 0
        self._force_ocr_for_ignore_areas = force_ocr
        self.metadata: Dict = {}
        self.sigflags: Optional[int] = None

        # masks are read and validated before the document is loaded, so an
        # invalid mask fails fast and leaves no document handle open
        self.create_abstract_ignore_areas(ignore_area_file, ignore_area)
        self.load_document()
        self.create_pixel_based_ignore_areas(force_ocr)

        if self.contains_barcodes and not self.stream_pages:
            self.identify_barcodes()

    def load_document(self):
        """Load the document, either as an image or a multi-page PDF, into Page objects."""
        suffix = self.file_path.suffix.lower()
        if suffix == '.pdf':
            if self.stream_pages:
                self._prepare_pdf_stream()
            else:
                self._load_pdf()
        elif suffix == '.pcl':
            self._load_pcl()
        elif suffix == '.ps':
            self._load_ps()
        else:
            self._load_image()
        if not self.stream_pages:
            self.page_count = len(self.pages)

    def _load_image(self):
        """Load a single image file as a Page object."""
        image = image_io.imread(self.file_path)
        # For images, the dpi is always 72 (default for OpenCV)
        self.dpi = 72
        if image is None:
            raise ValueError(f"Cannot load image from {self.file_path}")
        page = Page(image, page_number=1, dpi=self.dpi)
        page.is_pdf = False
        self.pages.append(page)

    def _load_pdf(self):
        """Load a PDF document, converting each page into a Page object."""
        try:
            import pymupdf
            pymupdf.TOOLS.set_aa_level(0)  # PyMuPDF
            with pymupdf.open(str(self.file_path)) as doc:
                self.metadata = doc.metadata
                self.sigflags = doc.get_sigflags()
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(dpi=self.dpi)
                    image = self._pixmap_to_bgr(pix)
                    page_obj = Page(image, page_number=page_num + 1, dpi=self.dpi)
                    page_obj.is_pdf = True
                    # text/dict/blocks are extracted lazily on first access
                    page_obj._pdf_text_source = (str(self.file_path), page_num)
                    page_obj.pdf_text_words = page.get_text("words", sort=True)
                    page_obj.rotation = page.rotation
                    page_obj.mediabox = tuple(page.mediabox)
                    page_obj.fonts = page.get_fonts()
                    page_obj.images = page.get_images()
                    page_obj.signatures = self._extract_signatures(page)
                    self.pages.append(page_obj)
            self.page_count = len(self.pages)
        except ImportError as exc:
            raise ImportError("PyMuPDF is required for PDF processing.") from exc

    @staticmethod
    def _pixmap_to_bgr(pix) -> np.ndarray:
        """Convert a PyMuPDF pixmap directly to a BGR uint8 array.

        Bit-identical to the former `tobytes("png")` + `cv2.imdecode`
        round-trip, without the PNG encode/decode cost.
        """
        buf = np.frombuffer(pix.samples, dtype=np.uint8)
        row_bytes = pix.width * pix.n
        if pix.stride != row_bytes:
            buf = buf.reshape(pix.height, pix.stride)[:, :row_bytes]
        image = buf.reshape(pix.height, pix.width, pix.n)
        if pix.n == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if pix.n == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    def _prepare_pdf_stream(self):
        try:
            import pymupdf
            pymupdf.TOOLS.set_aa_level(0)
            self._pdf_document = pymupdf.open(str(self.file_path))
            self.metadata = self._pdf_document.metadata
            self.sigflags = self._pdf_document.get_sigflags()
            self.page_count = len(self._pdf_document)
        except ImportError as exc:
            raise ImportError("PyMuPDF is required for PDF processing.") from exc

    def _render_pdf_page(self, page_index: int) -> Page:
        if self._pdf_document is None:
            self._prepare_pdf_stream()
        assert self._pdf_document is not None

        page = self._pdf_document.load_page(page_index)
        pix = page.get_pixmap(dpi=self.dpi)
        image = self._pixmap_to_bgr(pix)
        page_obj = Page(image, page_number=page_index + 1, dpi=self.dpi)
        page_obj.is_pdf = True
        # text/dict/blocks are extracted lazily on first access
        page_obj._pdf_text_source = (str(self.file_path), page_index)
        page_obj.pdf_text_words = page.get_text("words", sort=True)
        page_obj.rotation = page.rotation
        page_obj.mediabox = tuple(page.mediabox)
        page_obj.fonts = page.get_fonts()
        page_obj.images = page.get_images()
        page_obj.signatures = self._extract_signatures(page)

        self._apply_ignore_areas_to_page(page_obj, self._force_ocr_for_ignore_areas)
        if self.contains_barcodes:
            page_obj.identify_barcodes()
        return page_obj

    def get_page(self, page_index: int) -> Page:
        if not self.stream_pages:
            return self.pages[page_index]
        if page_index < 0 or page_index >= self.page_count:
            raise IndexError("Page index out of range")
        cached = self._page_cache.get(page_index)
        if cached is not None:
            self._page_cache.move_to_end(page_index)
            return cached
        page = self._render_pdf_page(page_index)
        self._page_cache[page_index] = page
        self._evict_page_cache()
        return page

    def release_page(self, page_index: int):
        if not self.stream_pages:
            return
        page = self._page_cache.pop(page_index, None)
        if page is not None:
            page.release_resources()

    def _evict_page_cache(self):
        while len(self._page_cache) > self.page_cache_size:
            index, page = self._page_cache.popitem(last=False)
            page.release_resources()

    def iter_pages(self, release: bool = None) -> Iterator[Page]:
        if release is None:
            release = self.stream_pages
        for idx in range(self.page_count):
            page = self.get_page(idx)
            yield page
            if release:
                self.release_page(idx)

    def iter_page_pairs(
        self,
        other: 'DocumentRepresentation',
        release: bool = None,
    ) -> Iterator[Tuple[Page, Page]]:
        if self.page_count != other.page_count:
            raise ValueError(page_count_mismatch_message(self.page_count, other.page_count))
        if release is None:
            release = self.stream_pages or other.stream_pages
        for idx in range(self.page_count):
            ref_page = self.get_page(idx)
            cand_page = other.get_page(idx)
            yield ref_page, cand_page
            if release:
                self.release_page(idx)
                other.release_page(idx)

    def close(self):
        if self.stream_pages:
            while self._page_cache:
                _, page = self._page_cache.popitem()
                page.release_resources()
        if self._pdf_document is not None:
            self._pdf_document.close()
            self._pdf_document = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __len__(self):
        return self.page_count

    def __del__(self):  # pragma: no cover - defensive cleanup
        try:
            self.close()
        except Exception:  # defensive: destructor must never raise
            pass

    def _render_print_job(self, args: List[str], renderer: str) -> List[np.ndarray]:
        """Run a Ghostscript/GhostPCL render into a private directory.

        Fails loudly when the renderer cannot start, exits non-zero, reports
        an interpreter error, or produces no pages.
        """
        output_image_directory = tempfile.mkdtemp(
            prefix=f"{self.filename_without_extension}-", dir=self.tmp_directory)
        try:
            output_filepath = os.path.join(output_image_directory, 'output-%d.png')
            args = [arg.replace('{OUTPUT}', output_filepath) for arg in args]
            output = run_print_job_renderer(args, renderer, self.file_path)
            file_num = len([f for f in os.listdir(output_image_directory) if f.endswith('.png')])
            require_rendered_pages(file_num, renderer, self.file_path, output)
            images = []
            for index in range(file_num):
                image_file = os.path.join(output_image_directory, f'output-{index + 1}.png')
                data = image_io.imread(image_file)
                if data is None:
                    raise AssertionError(
                        "No OpenCV Image could be created for file {} . Maybe the file is corrupt?".format(self.file_path))
                images.append(data)
            return images
        finally:
            shutil.rmtree(output_image_directory, ignore_errors=True)

    def _structural_pcl_page_count(self) -> Optional[int]:
        return structural_pcl_page_count(self.file_path)

    def _load_pcl(self):
        try:
            command = find_ghostpcl()
        except (OSError, TypeError):
            command = None
        if not command:
            raise AssertionError("No pcl6 executable found in path. Please install ghostPCL")

        args = [
            command,
            f'-J@PJL DEFAULT PAPER={str(self.printing_papersize).upper()}',
            '-dNOPAUSE',
            "-sDEVICE=png16m",
            f"-r{self.dpi}",
            "-sOutputFile={OUTPUT}",
            str(self.file_path),
        ]
        images = self._render_print_job(args, 'GhostPCL')
        expected = self._structural_pcl_page_count()
        if expected is not None and len(images) != expected:
            raise AssertionError(
                f"Rendering {self.file_path} produced {len(images)} page(s), but its PCL command "
                f"stream contains {expected} page(s). The document may be corrupt or not fully rendered.")
        for index, data in enumerate(images):
            if (index == 0 or index == len(images) - 1) and self.ignore_printfactory_envelope is True:
                logger.info("The printfactory envelope is ignored in page %s", index + 1)
                continue
            self.pages.append(Page(data, page_number=index + 1, dpi=self.dpi))
        if not self.pages:
            raise AssertionError(
                f"No pages of {self.file_path} are left after ignoring the printfactory envelope pages.")

    def _load_ps(self):
        try:
            command = find_ghostscript()
        except (OSError, TypeError):
            command = None
        if not command:
            raise AssertionError("No ghostscript executable found in path. Please install ghostscript")

        args = [
            command,
            f'-sPAPERSIZE={self.printing_papersize}',
            '-dNOPAUSE',
            "-dBATCH",
            "-dSAFER",
            "-sDEVICE=png16m",
            f"-r{self.dpi}",
            "-sOutputFile={OUTPUT}",
            str(self.file_path),
        ]
        for index, data in enumerate(self._render_print_job(args, 'Ghostscript')):
            self.pages.append(Page(data, page_number=index + 1, dpi=self.dpi))

    def get_barcodes(self):
        """Return a list of barcodes detected in the document."""
        barcodes = []
        if self.stream_pages:
            for idx in range(self.page_count):
                page = self.get_page(idx)
                barcodes.extend(page.barcodes)
                self.release_page(idx)
            return barcodes
        for page in self.pages:
            barcodes.extend(page.barcodes)
        return barcodes
    
    def apply_ocr(self, parallel: bool = False):
        """Apply OCR to each page of the document."""
        if parallel:
            with ThreadPoolExecutor() as executor:
                executor.map(lambda page: page.apply_ocr(self.ocr_engine), self.pages)
        else:
            for page in self.pages:
                page.apply_ocr(self.ocr_engine)

    def extract_text_from_pdf(self) -> str:
        """
        Attempt to extract text directly from a PDF document.
        Returns the text content if available, otherwise returns an empty string.
        """
        if not self.file_path.suffix == '.pdf':
            return ""

        try:
            import pymupdf
            pymupdf.TOOLS.set_aa_level(0)  # PyMuPDF
            with pymupdf.open(str(self.file_path)) as pdf:
                text_content = ""
                for page_num in range(len(pdf)):
                    page = pdf.load_page(page_num)
                    text_content += page.get_text("text")
                return text_content if text_content.strip() else ""
        except Exception as e:  # defensive: covers ImportError, PyMuPDF internal errors, and I/O failures
            logger.error("Failed to extract text from PDF: %s", e)
            return ""

    def compare_with(self, other_doc: 'DocumentRepresentation') -> bool:
        """Compare this document with another document."""
        if self.page_count != other_doc.page_count:
            raise ValueError(page_count_mismatch_message(self.page_count, other_doc.page_count))
        
        # Compare page by page
        for page_self, page_other in self.iter_page_pairs(other_doc, release=True):
            result = page_self.compare_with(page_other)
            similar = result[0] if isinstance(result, tuple) and result else bool(result)
            if not similar:
                return False
        return True

    def create_abstract_ignore_areas(self, ignore_area_file: Union[str, dict, list], ignore_area: Union[str, dict, list]):
        """Read the masks of the mask file and the inline mask, combined, and validate them."""
        if not ignore_area_file and not ignore_area:
            return
        ignore_area_manager = IgnoreAreaManager(ignore_area_file=ignore_area_file, mask=ignore_area)
        self.abstract_ignore_areas = validate_ignore_areas(ignore_area_manager.read_ignore_areas())

    def create_pixel_based_ignore_areas(self, force_ocr: bool = False):
        """Apply ignore areas to each page of the document."""
        if self.stream_pages:
            self._force_ocr_for_ignore_areas = force_ocr
            return

        for page in self.pages:
            self._apply_ignore_areas_to_page(page, force_ocr)

    def _apply_ignore_areas_to_page(self, page: Page, force_ocr: bool = False):
        if not self.abstract_ignore_areas:
            return
        for ignore_area in self.abstract_ignore_areas:
            if not mask_applies_to_page(ignore_area, page.page_number):
                continue  # and no OCR for a pattern mask of another page
            if ignore_area.get('type') in ['pattern', 'line_pattern', 'word_pattern']:
                if (force_ocr or not page.pdf_text_data) and not page.ocr_performed:
                    page.apply_ocr(ocr_engine=self.ocr_engine)
            page._process_ignore_area(ignore_area)
        page.apply_pixel_masks_to_pdf_text()

    def get_text_from_area(self, area: Dict, force_ocr: bool = False):
        """Extract text content from a specific area of the document."""
        text_content = ""
        for page in self.pages:
            text_content += page._get_text_from_area(area, force_ocr) + " "
        return text_content.strip()

    def get_pdf_structure(self, config: Optional[StructureExtractionConfig] = None) -> DocumentStructure:
        """Return a structural representation (layout + text) for every PDF page."""
        if self.file_path.suffix.lower() != '.pdf':
            raise ValueError("PDF structure extraction is only supported for PDF files.")
        config = config or StructureExtractionConfig()
        pages = [page.get_pdf_structure(config=config) for page in self.pages]
        return DocumentStructure(pages=pages, config=config)

    def get_text_content(self):
        """Return the concatenated per-page OCR text content."""
        return " ".join(str(page.get_text_content()) for page in self.pages)

    def get_text(self, force_ocr: bool = False, tesseract_config: str = TESSERACT_CONFIG):
        """Extract text content from the document."""
        # If doc is pdf, extract text directly from pdf
        text_content = ""
        if force_ocr:
            for page in self.pages:
                text_content += page._get_text(force_ocr, ocr_engine=self.ocr_engine, tesseract_config=tesseract_config) + " "
            return text_content.strip()
        if self.file_path.suffix == '.pdf':
            text_content = self.extract_text_from_pdf()
            return text_content
        else:
            # If OCR is not forced, extract text from the OCR data
            for page in self.pages:
                text_content += page._get_text(force_ocr, ocr_engine=self.ocr_engine, tesseract_config=tesseract_config) + " "
        return text_content.strip()

    def identify_barcodes(self):
        """Detect barcodes in all pages."""
        if self.stream_pages:
            for idx in range(self.page_count):
                page = self.get_page(idx)
                page.identify_barcodes()
                self.release_page(idx)
            return
        for page in self.pages:
            page.identify_barcodes()

    def save_images(self, output_dir: str):
        """Save all pages as images to the specified directory."""
        os.makedirs(output_dir, exist_ok=True)
        for page in self.pages:
            output_path = os.path.join(output_dir, f'page_{page.page_number}.png')
            if not image_io.imwrite(output_path, page.image):
                logger.warning("Could not write page image %s", output_path)

    def compare_visuals(self, other_doc: 'DocumentRepresentation'):
        """Compare images between two documents."""
        return self.compare_with(other_doc)

    @staticmethod
    def _extract_signatures(page):
        signatures = []
        try:
            widgets = page.widgets()
        except Exception:  # defensive: PyMuPDF may raise varied errors on malformed PDFs
            widgets = []
        if not widgets:
            return signatures
        for widget in widgets:
            if getattr(widget, "is_signed", False):
                signatures.append(
                    [
                        getattr(widget, "field_name", ""),
                        getattr(widget, "field_label", ""),
                        getattr(widget, "field_value", ""),
                    ]
                )
        return signatures


def make_text(words):
    """Return textstring output of get_text("words").
    Word items are sorted for reading sequence left to right,
    top to bottom.
    """
    line_dict = {}  # key: vertical coordinate, value: list of words
    words.sort(key=lambda w: w[0])  # sort by horizontal coordinate
    for w in words:  # fill the line dictionary
        y1 = round(w[3], 1)  # bottom of a word: don't be too picky!
        word = w[4]  # the text of the word
        line = line_dict.get(y1, [])  # read current line content
        line.append(word)  # append new word
        line_dict[y1] = line  # write back to dict
    lines = list(line_dict.items())
    lines.sort()  # sort vertically
    return "\n".join([" ".join(line[1]) for line in lines])
