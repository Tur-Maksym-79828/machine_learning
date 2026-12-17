import numpy as np
import pytest

from preprocessing import InvalidInput, normalize, valid_range, validate_and_prepare

MEAN, STD = 0.2856, 0.3527
LOW, HIGH = valid_range(MEAN, STD)


def test_normalize_maps_black_and_white_to_the_range_limits():
    out = normalize(np.array([[0, 255]], dtype=np.uint8), MEAN, STD)
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(LOW, abs=1e-6)
    assert out[0, 1] == pytest.approx(HIGH, abs=1e-6)


def test_normalize_of_the_mean_gray_is_zero():
    gray = np.full((28, 28), round(MEAN * 255), dtype=np.uint8)
    assert abs(normalize(gray, MEAN, STD).mean()) < 0.01


def test_valid_image_gets_the_model_shape_and_type():
    x = validate_and_prepare(np.zeros((28, 28)).tolist(), LOW, HIGH)
    assert x.shape == (1, 1, 28, 28) and x.dtype == np.float32


@pytest.mark.parametrize("bad", [
    np.zeros((27, 28)).tolist(),
    np.zeros((28, 28, 1)).tolist(),
    [0.0] * 784,
    5.0,
    [[0.0] * 28] * 27 + [[0.0] * 27],       # ragged rows
])
def test_wrong_shape_is_rejected(bad):
    with pytest.raises(InvalidInput):
        validate_and_prepare(bad, LOW, HIGH)


def test_non_numbers_are_rejected():
    with pytest.raises(InvalidInput, match="numbers"):
        validate_and_prepare([["a"] * 28] * 28, LOW, HIGH)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_rejected(value):
    image = np.zeros((28, 28))
    image[3, 4] = value
    with pytest.raises(InvalidInput, match="NaN or infinite"):
        validate_and_prepare(image.tolist(), LOW, HIGH)


def test_values_outside_the_normalised_range_are_rejected():
    raw_pixels = np.full((28, 28), 128.0)        # forgot to normalise
    with pytest.raises(InvalidInput, match="normalised"):
        validate_and_prepare(raw_pixels.tolist(), LOW, HIGH)


def test_the_range_limits_themselves_are_accepted():
    image = np.full((28, 28), LOW)
    image[0, 0] = HIGH
    validate_and_prepare(image.tolist(), LOW, HIGH)
