import numpy as np
import pytest

from app.monitoring import detect_drift, image_features, input_hash, psi, retraining_decision
from app.preprocessing import (MEAN, STD, VALID_MAX, VALID_MIN, InputValidationError, normalize_raw,
                               softmax, validate_image)


def test_normalize_raw_matches_training_formula():
    raw = np.array([[0, 255] * 14] * 28, dtype=np.uint8)
    out = normalize_raw(raw)
    assert out.dtype == np.float32
    assert out.shape == (28, 28)
    assert np.isclose(out[0, 0], (0.0 - MEAN) / STD, atol=1e-6)
    assert np.isclose(out[0, 1], (1.0 - MEAN) / STD, atol=1e-6)


def test_normalize_raw_rejects_bad_values():
    with pytest.raises(InputValidationError):
        normalize_raw(np.full((28, 28), 300))
    with pytest.raises(InputValidationError):
        normalize_raw(np.zeros((28, 27)))


def test_validate_image_accepts_normalized_input(normalized_images):
    x = validate_image(normalized_images[0].tolist())
    assert x.shape == (1, 1, 28, 28)
    assert x.dtype == np.float32


def test_validate_image_accepts_range_limits():
    assert validate_image(np.full((28, 28), VALID_MIN)).shape == (1, 1, 28, 28)
    assert validate_image(np.full((28, 28), VALID_MAX)).shape == (1, 1, 28, 28)


@pytest.mark.parametrize("image, message", [
    (np.zeros((27, 28)), "shape"),
    (np.zeros((28, 28, 1)), "shape"),
    (np.zeros(784), "shape"),
    ([[0.0] * 28] * 27 + [[0.0] * 10], "rows of equal length"),
    (np.full((28, 28), 255.0), "normalized"),
    (np.full((28, 28), -5.0), "normalized"),
])
def test_validate_image_rejects_bad_input(image, message):
    with pytest.raises(InputValidationError, match=message):
        validate_image(image)


def test_validate_image_rejects_nan():
    x = np.zeros((28, 28), dtype=np.float32)
    x[3, 4] = np.nan
    with pytest.raises(InputValidationError, match="NaN"):
        validate_image(x)


def test_softmax_is_a_distribution_and_stable():
    p = softmax(np.array([[1000.0, 1001.0, 999.0] + [0.0] * 7]))
    assert p.shape == (1, 10)
    assert np.isclose(p.sum(), 1.0, atol=1e-6)
    assert np.isfinite(p).all()
    assert p.argmax() == 1


def test_input_hash_is_deterministic(normalized_images):
    a, b = normalized_images[0], normalized_images[1]
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
    assert len(input_hash(a)) == 16


def test_image_features_ranges(normalized_images):
    f = image_features(normalized_images[:10])
    assert set(f) == {"mean_intensity", "std_intensity", "ink_fraction"}
    assert all(v.shape == (10,) for v in f.values())
    assert ((f["ink_fraction"] >= 0) & (f["ink_fraction"] <= 1)).all()


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.1
    assert psi(ref, rng.normal(1.0, 1, 2000)) > 0.2


def test_detect_drift_on_shifted_images(normalized_images):
    from app.config import load_config, resolve
    from app.monitoring import load_reference
    ref = load_reference(resolve(load_config()["monitoring"]["reference"]))

    def records(x):
        f = image_features(x)
        return [{"status": 200, "features": {k: float(v[i]) for k, v in f.items()}} for i in range(len(x))]

    normal = detect_drift(ref, records(normalized_images[:200]))
    shifted = detect_drift(ref, records(np.clip(normalized_images[:200] + 0.5, VALID_MIN, VALID_MAX)))
    assert normal["status"] == "ok" and not normal["alert"]
    assert shifted["alert"]
    assert shifted["features"]["mean_intensity"]["ks_p_value"] < 0.01
    assert detect_drift(ref, records(normalized_images[:5]))["status"] == "insufficient_data"


def test_retraining_policy():
    assert not retraining_decision([False, True, True])["retrain"]
    assert retraining_decision([False, True, True, True])["retrain"]
    assert not retraining_decision([True, True, False])["retrain"]
    assert retraining_decision([False], baseline_accuracy=0.89, current_accuracy=0.83)["retrain"]
    assert not retraining_decision([False], baseline_accuracy=0.89, current_accuracy=0.86)["retrain"]
