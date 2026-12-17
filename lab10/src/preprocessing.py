"""Input schema, normalisation and validation of one image.

Schema: a 28x28 array of float32 values, normalised as
(pixel / 255 - mean) / std with the training mean and std.
"""
import numpy as np

IMAGE_SHAPE = (28, 28)
RANGE_TOLERANCE = 1e-3


class InvalidInput(ValueError):
    """The request does not follow the input schema. The message is for the client."""


def normalize(raw, mean, std):
    """Raw uint8 pixels (0-255) to the model input scale."""
    return ((np.asarray(raw, dtype=np.float32) / 255 - mean) / std).astype(np.float32)


def valid_range(mean, std):
    """Smallest and largest value a normalised pixel can take."""
    return (0 - mean) / std, (1 - mean) / std


def validate_and_prepare(image, low, high):
    """Check shape, type and range; return float32 of shape (1, 1, 28, 28)."""
    try:
        array = np.asarray(image, dtype=np.float64)
    except (ValueError, TypeError):
        raise InvalidInput("image must be a 28x28 array of numbers") from None
    if array.shape != IMAGE_SHAPE:
        raise InvalidInput(
            f"image must have shape 28x28, got {'x'.join(map(str, array.shape)) or 'a scalar'}")
    if not np.isfinite(array).all():
        raise InvalidInput("image contains NaN or infinite values")
    if array.min() < low - RANGE_TOLERANCE or array.max() > high + RANGE_TOLERANCE:
        raise InvalidInput(
            f"pixel values must be normalised and lie in [{low:.3f}, {high:.3f}], "
            f"got values from {array.min():.3f} to {array.max():.3f}")
    return array.astype(np.float32).reshape(1, 1, *IMAGE_SHAPE)
