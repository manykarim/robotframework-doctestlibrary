"""Structural similarity (SSIM) with OpenCV and NumPy.

Computes the same values as scikit-image's
``skimage.metrics.structural_similarity`` with its defaults (uniform window,
sample covariance, K1=0.01, K2=0.03, reflected borders, mean over the map
without the window's border), so the library needs no scikit-image.
"""

from typing import Literal, Tuple, Union, overload

import cv2
import numpy as np

K1 = 0.01
K2 = 0.03


@overload
def structural_similarity(
    image_a: np.ndarray, image_b: np.ndarray, win_size: int = ...,
    data_range: float = ..., full: Literal[False] = ...,
) -> float: ...


@overload
def structural_similarity(
    image_a: np.ndarray, image_b: np.ndarray, win_size: int = ...,
    data_range: float = ..., *, full: Literal[True],
) -> Tuple[float, np.ndarray]: ...


def structural_similarity(
    image_a: np.ndarray,
    image_b: np.ndarray,
    win_size: int = 7,
    data_range: float = 255.0,
    full: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Mean SSIM of two 2-D images, and the SSIM map when ``full`` is set."""
    if image_a.shape != image_b.shape:
        raise ValueError("Input images must have the same dimensions.")
    if image_a.ndim != 2:
        raise ValueError("Input images must be 2-D (grayscale).")
    if data_range <= 0:
        raise ValueError("data_range must be positive.")
    if win_size < 3 or win_size % 2 == 0:
        raise ValueError("win_size must be an odd integer of at least 3.")
    if min(image_a.shape) < win_size:
        raise ValueError("win_size exceeds image extent.")

    a = image_a.astype(np.float64)
    b = image_b.astype(np.float64)

    def window_mean(values: np.ndarray) -> np.ndarray:
        return cv2.blur(values, (win_size, win_size), borderType=cv2.BORDER_REFLECT)

    samples = win_size * win_size
    covariance_norm = samples / (samples - 1.0)  # sample covariance
    mean_a, mean_b = window_mean(a), window_mean(b)
    var_a = covariance_norm * (window_mean(a * a) - mean_a * mean_a)
    var_b = covariance_norm * (window_mean(b * b) - mean_b * mean_b)
    cov_ab = covariance_norm * (window_mean(a * b) - mean_a * mean_b)

    c1 = (K1 * data_range) ** 2
    c2 = (K2 * data_range) ** 2
    ssim_map = ((2 * mean_a * mean_b + c1) * (2 * cov_ab + c2)) / (
        (mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)
    )

    pad = (win_size - 1) // 2
    mean_ssim = float(ssim_map[pad:ssim_map.shape[0] - pad, pad:ssim_map.shape[1] - pad].mean())
    if full:
        return mean_ssim, ssim_map
    return mean_ssim
