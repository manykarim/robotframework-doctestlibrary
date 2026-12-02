"""Colour changes that keep the brightness (issue #177).

The page comparison works on grayscale, so a red area replaced by a green
one of the same grey value is invisible to it. A pixel counts as
colour-only when its Lab chroma differs by more than ``CHROMA_LEVEL`` while
its grey value stays within ``GREY_LEVEL``, both box-blurred over
``WINDOW`` px. The blur makes the check immune to the chroma noise of JPEG
subsampling and of anti-aliased edges (measured: 0 pixels on 52 noise pairs);
it also means 1-2 px thin coloured lines are not detected.
"""

from typing import Optional

import cv2
import numpy as np

WINDOW = 7
CHROMA_LEVEL = 20
GREY_LEVEL = 20
REVIEW_GAIN = 4  # chroma difference scaled for the review image


def _color(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def chroma_difference(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Blurred Lab chroma difference per pixel (float32)."""
    lab_a, lab_b = (cv2.cvtColor(_color(image), cv2.COLOR_BGR2LAB).astype(np.float32)
                    for image in (reference, candidate))
    blurred = cv2.blur(lab_a[..., 1:] - lab_b[..., 1:], (WINDOW, WINDOW))
    return np.sqrt((blurred ** 2).sum(axis=-1))


def colour_only_mask(reference: np.ndarray, candidate: np.ndarray,
                     chroma: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels whose colour changed while their brightness did not."""
    if chroma is None:
        chroma = chroma_difference(reference, candidate)
    grey = cv2.blur(cv2.absdiff(cv2.cvtColor(_color(reference), cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(_color(candidate), cv2.COLOR_BGR2GRAY)).astype(np.float32),
                    (WINDOW, WINDOW))
    return (chroma > CHROMA_LEVEL) & (grey <= GREY_LEVEL)


def review_image(chroma: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """uint8 image of the colour-only change strength, for the diff view and region ranking."""
    strength = np.clip(chroma * REVIEW_GAIN, 0, 255).astype(np.uint8)
    strength[~mask] = 0
    return strength
