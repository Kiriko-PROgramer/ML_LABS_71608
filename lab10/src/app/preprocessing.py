import numpy as np

from .config import load_model_card

_CARD = load_model_card()
MEAN = float(_CARD["preprocessing"]["mean"])
STD = float(_CARD["preprocessing"]["std"])
HEIGHT, WIDTH = _CARD["input_schema"]["shape"]
VALID_MIN = (0.0 - MEAN) / STD
VALID_MAX = (1.0 - MEAN) / STD
TOLERANCE = 1e-3
CLASSES = list(_CARD["output_schema"]["classes"])


class InputValidationError(ValueError):
    pass


def normalize_raw(raw):
    arr = np.asarray(raw)
    if arr.shape[-2:] != (HEIGHT, WIDTH):
        raise InputValidationError(f"raw image must end with shape [{HEIGHT}, {WIDTH}], got {list(arr.shape)}")
    if arr.min() < 0 or arr.max() > 255:
        raise InputValidationError("raw pixel values must be in [0, 255]")
    return ((arr.astype(np.float32) / 255.0 - MEAN) / STD).astype(np.float32)


def validate_image(image):
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputValidationError(f"image must be a {HEIGHT}x{WIDTH} array of numbers (rows of equal length)")
    if arr.shape != (HEIGHT, WIDTH):
        raise InputValidationError(f"image must have shape [{HEIGHT}, {WIDTH}], got {list(arr.shape)}")
    if not np.isfinite(arr).all():
        raise InputValidationError("image contains NaN or infinite values")
    lo, hi = VALID_MIN - TOLERANCE, VALID_MAX + TOLERANCE
    a_min, a_max = float(arr.min()), float(arr.max())
    if a_min < lo or a_max > hi:
        raise InputValidationError(
            f"pixel values must be normalized as (x/255 - {MEAN:.4f}) / {STD:.4f}, i.e. in "
            f"[{VALID_MIN:.4f}, {VALID_MAX:.4f}]; got min={a_min:.4f}, max={a_max:.4f}"
        )
    return arr.reshape(1, 1, HEIGHT, WIDTH)


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
