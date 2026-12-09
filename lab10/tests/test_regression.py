import numpy as np

from app.config import load_config, regression_threshold
from app.model import Predictor


def test_fixture_is_fixed(fixture_data):
    images, labels = fixture_data
    assert images.shape == (1000, 28, 28)
    assert images.dtype == np.uint8
    assert labels.shape == (1000,)
    assert set(np.unique(labels)) == set(range(10))


def test_regression_accuracy(normalized_images, fixture_data):
    _, labels = fixture_data
    predictor = Predictor()
    probs = predictor.predict_proba(normalized_images[:, None])
    accuracy = float((probs.argmax(axis=1) == labels).mean())
    threshold = regression_threshold()
    reg = load_config()["regression"]
    print(f"regression accuracy={accuracy:.4f} threshold={threshold:.4f} "
          f"(lab8 {reg['lab8_accuracy']} - margin {reg['margin']})")
    assert accuracy >= threshold, f"accuracy {accuracy:.4f} < threshold {threshold:.4f}"
