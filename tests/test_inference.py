from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from app.inference import decode_upload, preprocess_image, predict
from app.constants import CLASSES


def test_upload_png():
    buffer = BytesIO()
    Image.new("RGB", (320, 240), "white").save(buffer, format="PNG")
    assert decode_upload(buffer.getvalue()).mode == "RGB"


def test_upload_rejects_invalid_bytes():
    with pytest.raises(ValueError):
        decode_upload(b"not an image")


def test_preprocess_shape_and_range():
    image = Image.new("RGB", (320, 240), "white")
    arr = preprocess_image(image)
    assert arr.shape == (1, 224, 224, 3)
    assert np.isfinite(arr).all()
    assert arr.min() >= -1.001 and arr.max() <= 1.001


def test_prediction_class_order():
    class FakeModel:
        def predict(self, x, verbose=0):
            assert x.shape == (1, 224, 224, 3)
            return np.array([[0.01, 0.01, 0.01, 0.95, 0.01, 0.01]], dtype=np.float32)
    result = predict(FakeModel(), Image.new("RGB", (320, 240), "white"))
    assert result.label == CLASSES[3] == "paper"
