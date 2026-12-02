"""Image and model file access that works with any path on every OS.

``cv2.imread``, ``cv2.imwrite`` and ``cv2.dnn.readNet`` open files through the
narrow-character C API on Windows, so paths with non-ASCII characters (a user
folder like ``C:\\Users\\Müller``, an output directory with umlauts) fail. These
helpers read and write the bytes with Python's file API and use OpenCV only
as codec. They keep OpenCV's contract: ``imread`` returns ``None`` and
``imwrite`` returns ``False`` instead of raising.
"""

import os
from typing import Optional, Sequence

import cv2
import numpy as np

_ERRORS = (OSError, ValueError, cv2.error)


def imread(path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read an image like ``cv2.imread``; ``None`` when missing or undecodable."""
    try:
        data = np.fromfile(os.fspath(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except _ERRORS:
        return None


def imwrite(path, image, params: Sequence[int] = ()) -> bool:
    """Write an image like ``cv2.imwrite``; the format follows the extension."""
    try:
        path = os.fspath(path)
        ok, buffer = cv2.imencode(os.path.splitext(path)[1], image, list(params))
        if not ok:
            return False
        buffer.tofile(path)
        return True
    except _ERRORS:
        return False


def read_net(path):
    """Load a ``cv2.dnn`` model; TensorFlow ``.pb`` models are read from bytes."""
    path = os.fspath(path)
    if path.lower().endswith(".pb"):
        with open(path, "rb") as handle:
            return cv2.dnn.readNetFromTensorflow(np.frombuffer(handle.read(), dtype=np.uint8))
    return cv2.dnn.readNet(path)
