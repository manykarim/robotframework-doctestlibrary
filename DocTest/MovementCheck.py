"""Decide whether the differences of a page are content that moved.

Used by ``Compare Images`` with ``move_tolerance`` (issues #181, #182). Every
changed region must be explained by one shift of at most the tolerance:

- regions are connected groups of changed pixels, at least 8x8 px;
- the shift is found with one metric (``TM_SQDIFF_NORMED``), in both
  directions, on edge-padded images so the page border does not clip it;
- the shift is accepted only when the content at that offset reproduces the
  changed pixels: at most 1% of them may lack a value within 20 grey levels
  in the other image's 3x3 neighbourhood (anti-aliasing of a moved edge
  lands between its neighbours), checked in both directions;
- an offset of 0 is a sub-pixel move only when the changed pixels match
  within one grey level of the other image's 3x3 neighbourhood and the
  region got both darker and lighter (ink moved). Bolding, thinning or a
  thicker border change one way only. Otherwise the region "changed in
  place". A flat region cannot be located. Both fail.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

CHANGE_LEVEL = 20          # a pixel changed when a channel differs by more
NEIGHBOURHOOD_LEVEL = 20   # slack against the 3x3 neighbourhood range at the offset
SUBPIXEL_LEVEL = 1         # the same slack at offset 0: only a sub-pixel move fits
SUBPIXEL_BALANCE = 0.3     # a sub-pixel move darkens one edge and lightens the other
SUBPIXEL_FRAGMENT = 10     # changed pixels below which a fragment need not be balanced
MAX_RESIDUAL = 0.01        # share of changed pixels a shift may leave unexplained
ROUNDING_PIXELS = 2        # ... or this many in a region of ROUNDING_MIN_REGION changed pixels
ROUNDING_MIN_REGION = 100  # (anti-aliasing at glyph tips); a tiny change never gets the slack
MIN_REGION_SIZE = 8
SPLIT_DILATION = 2         # changed pixels closer than this belong to one region
FLAT_RANGE = 4             # a region whose channels vary less cannot be located
DISTANCE_SLACK = 0.5       # distances are compared to the nearest whole pixel

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass
class RegionVerdict:
    box: Box
    moved: bool
    distance: Optional[float] = None
    offset: Optional[Tuple[int, int]] = None
    reason: str = ""

    @property
    def rect(self) -> Dict[str, int]:
        x0, y0, x1, y1 = self.box
        return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


def _color(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def changed_pixels(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels where a channel differs by more than CHANGE_LEVEL."""
    return cv2.absdiff(_color(reference), _color(candidate)).max(axis=2) > CHANGE_LEVEL


def _grow(box: Box, width: int, height: int, size: int = MIN_REGION_SIZE) -> Box:
    x0, y0, x1, y1 = box
    if x1 - x0 < size:
        x0 = max(0, min((x0 + x1) // 2 - size // 2, width - size))
        x1 = min(width, x0 + size)
    if y1 - y0 < size:
        y0 = max(0, min((y0 + y1) // 2 - size // 2, height - size))
        y1 = min(height, y0 + size)
    return x0, y0, x1, y1


def split_regions(changed: np.ndarray, rects: Iterable[Dict[str, int]]) -> List[Box]:
    """Boxes of the connected changed-pixel groups inside each rectangle."""
    height, width = changed.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * SPLIT_DILATION + 1,) * 2)
    boxes: List[Box] = []
    for rect in rects:
        x0, y0 = max(0, int(rect["x"])), max(0, int(rect["y"]))
        x1 = min(width, int(rect["x"]) + int(rect["width"]))
        y1 = min(height, int(rect["y"]) + int(rect["height"]))
        if x1 <= x0 or y1 <= y0:
            continue
        inside = changed[y0:y1, x0:x1].astype(np.uint8)
        if not inside.any():
            boxes.append(_grow((x0, y0, x1, y1), width, height))
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(inside, kernel))
        for index in range(1, count):
            x, y, w, h = (int(value) for value in stats[index][:4])
            boxes.append(_grow((x0 + x, y0 + y, x0 + x + w, y0 + y + h), width, height))
    return boxes


class _Padded:
    """An image padded by the search margin, with its 3x3 neighbourhood range."""

    def __init__(self, image: np.ndarray, margin: int):
        self.image = cv2.copyMakeBorder(_color(image), margin, margin, margin, margin, cv2.BORDER_REPLICATE)
        self.low = cv2.erode(self.image, None)
        self.high = cv2.dilate(self.image, None)


def _residual(source: np.ndarray, low: np.ndarray, high: np.ndarray, mask: np.ndarray, level: int) -> float:
    """Share of masked ``source`` pixels outside the [low, high] neighbourhood range (+ level).

    ``low``/``high`` come from the whole image, so a region boundary through
    a glyph does not cut its neighbourhood off.
    """
    count = int(mask.sum())
    if not count:
        return 0.0
    outside = cv2.max(cv2.subtract(low, source), cv2.subtract(source, high)).max(axis=2)
    unexplained = int((outside[mask] > level).sum())
    if count >= ROUNDING_MIN_REGION and unexplained <= ROUNDING_PIXELS:
        return 0.0
    return unexplained / count


def _residual_at(a: _Padded, b: _Padded, mask: np.ndarray, box: Box, offset: Tuple[int, int], level: int) -> float:
    """Residual of ``a``'s box against ``b``'s box shifted by ``offset``."""
    x0, y0, x1, y1 = box
    dx, dy = offset
    return _residual(a.image[y0:y1, x0:x1], b.low[y0 + dy:y1 + dy, x0 + dx:x1 + dx],
                     b.high[y0 + dy:y1 + dy, x0 + dx:x1 + dx], mask, level)


def _ink_moved(ref: np.ndarray, cand: np.ndarray, mask: np.ndarray) -> bool:
    """True when the changed pixels got both darker and lighter, as in a move."""
    delta = (cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY).astype(np.int16)
             - cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.int16))[mask]
    darker, lighter = int((delta < -CHANGE_LEVEL).sum()), int((delta > CHANGE_LEVEL).sum())
    if darker + lighter <= SUBPIXEL_FRAGMENT:
        return True
    return min(darker, lighter) >= SUBPIXEL_BALANCE * max(darker, lighter)


def locate(reference: np.ndarray, candidate: np.ndarray, changed: np.ndarray,
           box: Box, tolerance: int) -> RegionVerdict:
    """Find the shift (within the tolerance) that explains a changed region."""
    margin = tolerance + 2
    return _locate(_Padded(reference, margin), _Padded(candidate, margin),
                   _pad_mask(changed, margin), box, tolerance)


def _pad_mask(changed: np.ndarray, margin: int) -> np.ndarray:
    return cv2.copyMakeBorder(changed.astype(np.uint8), margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=0).astype(bool)


def _locate(ref: _Padded, cand: _Padded, chg: np.ndarray, box: Box, tolerance: int) -> RegionVerdict:
    margin = tolerance + 2
    padded_box = tuple(value + margin for value in box)
    x0, y0, x1, y1 = padded_box
    reasons = []
    best: Optional[RegionVerdict] = None
    for name, source, target, sign in (("ref->cand", ref, cand, 1), ("cand->ref", cand, ref, -1)):
        template = source.image[y0:y1, x0:x1]
        if int((template.max(axis=(0, 1)).astype(int) - template.min(axis=(0, 1))).max()) <= FLAT_RANGE:
            reasons.append(f"{name}: flat region, cannot be located")
            continue
        search = target.image[y0 - margin:y1 + margin, x0 - margin:x1 + margin]
        scores = cv2.matchTemplate(cv2.cvtColor(search, cv2.COLOR_BGR2GRAY),
                                   cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), cv2.TM_SQDIFF_NORMED)
        ys, xs = np.nonzero(scores <= float(scores.min()) + 1e-6)
        dx, dy = min(((int(x) - margin, int(y) - margin) for x, y in zip(xs, ys, strict=True)),
                     key=lambda shift: shift[0] ** 2 + shift[1] ** 2)
        dx, dy = sign * dx, sign * dy            # offset from reference to candidate
        here = chg[y0:y1, x0:x1]
        if (dx, dy) == (0, 0):
            # a sub-pixel move: the changed pixels lie between their
            # neighbours' values in the other image (not bolding, not a thicker line)
            subpixel = here.any() and _ink_moved(
                ref.image[y0:y1, x0:x1], cand.image[y0:y1, x0:x1], here
            ) and max(
                _residual_at(ref, cand, here, padded_box, (0, 0), SUBPIXEL_LEVEL),
                _residual_at(cand, ref, here, padded_box, (0, 0), SUBPIXEL_LEVEL),
            ) <= MAX_RESIDUAL
            if subpixel:
                best = best or RegionVerdict(box, True, DISTANCE_SLACK, (0, 0), "sub-pixel move")
            else:
                reasons.append(f"{name}: best match at offset 0, changed in place")
            continue
        forward = here | chg[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        backward = here | chg[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        unexplained = max(
            _residual_at(ref, cand, forward, padded_box, (dx, dy), NEIGHBOURHOOD_LEVEL),
            _residual_at(cand, ref, backward, padded_box, (-dx, -dy), NEIGHBOURHOOD_LEVEL),
        )
        if unexplained > MAX_RESIDUAL:
            reasons.append(f"{name}: offset ({dx}, {dy}) leaves {unexplained:.1%} "
                           "of the changed pixels unexplained")
            continue
        distance = float(np.hypot(dx, dy))
        if best is None or distance < (best.distance or 0.0):
            best = RegionVerdict(box, True, distance, (dx, dy), f"offset ({dx}, {dy})")
    if best is not None:
        return best
    return RegionVerdict(box, False, reason="; ".join(reasons))


def check_movement(reference: np.ndarray, candidate: np.ndarray,
                   rects: Iterable[Dict[str, int]], tolerance: int) -> List[RegionVerdict]:
    """One verdict per changed region; a region passes when it moved within the tolerance."""
    tolerance = int(tolerance)
    margin = tolerance + 2
    changed = changed_pixels(reference, candidate)
    ref, cand, chg = _Padded(reference, margin), _Padded(candidate, margin), _pad_mask(changed, margin)
    verdicts = []
    for box in split_regions(changed, rects):
        verdict = _locate(ref, cand, chg, box, tolerance)
        if verdict.moved and verdict.distance is not None and verdict.distance > tolerance + DISTANCE_SLACK:
            verdict = RegionVerdict(box, False, verdict.distance, verdict.offset,
                                    f"moved {verdict.distance:.2f} px, more than the tolerated {tolerance} px")
        verdicts.append(verdict)
    return verdicts


def changed_in_place(reference: np.ndarray, candidate: np.ndarray, rect: Dict[str, int]) -> bool:
    """True when a region's pixels differ although its content did not move."""
    ref, cand = _Padded(reference, 0), _Padded(candidate, 0)
    x0, y0 = max(0, int(rect["x"])), max(0, int(rect["y"]))
    x1 = min(ref.image.shape[1], int(rect["x"]) + int(rect["width"]))
    y1 = min(ref.image.shape[0], int(rect["y"]) + int(rect["height"]))
    if x1 <= x0 or y1 <= y0 or ref.image.shape != cand.image.shape:
        return False
    box = (x0, y0, x1, y1)
    mask = changed_pixels(ref.image[y0:y1, x0:x1], cand.image[y0:y1, x0:x1])
    return max(_residual_at(ref, cand, mask, box, (0, 0), NEIGHBOURHOOD_LEVEL),
               _residual_at(cand, ref, mask, box, (0, 0), NEIGHBOURHOOD_LEVEL)) > MAX_RESIDUAL
