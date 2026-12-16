from types import SimpleNamespace

import numpy as np
import pytest

from lipla.inferencers.ocr_box_nms import keep_ocr_box_indices
from lipla.inferencers.openocrv2 import (
    OpenOCRv2,
    decode_detection,
    preprocess_det,
    preprocess_rec,
)


def _quad(x):
    return np.array([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]])


def test_nms_keeps_higher_score_and_neighbor():
    assert keep_ocr_box_indices([_quad(0), _quad(4), _quad(12)], [0.3, 0.9, 0.8]) == [
        1,
        2,
    ]
    assert keep_ocr_box_indices([_quad(0), _quad(0)], [0.8, 0.8]) == [0]
    assert keep_ocr_box_indices([], []) == []


def test_detection_suppresses_overlap_before_recognition_and_masks_padding():
    dense = np.full((1, 1, 12, 16), -30, dtype=np.float32)
    dense[0, 0, 2, 2:4] = (8, 12)
    dense[0, 0, 2, 9] = 10
    dense[0, 0, 10, 1] = 15  # Letterbox padding.
    coefficients = np.ones((1, 1, 12, 16), dtype=np.float32)
    basis = np.array([[-1, -1, 2, -1, 2, 2, -1, 2]], dtype=np.float32)
    out = decode_detection(
        [dense, dense, coefficients, basis], (32, 64), (1, 1), (32, 64), 0.30
    )
    assert len(out) == 2
    assert [quad[0] for quad in out] == [[8, 4], [32, 4]]
    assert (
        len(
            decode_detection(
                [dense, dense, coefficients, basis], (32, 64), (1, 1), (32, 64), 0.75
            )
        )
        == 3
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (32, (64, 64)),
        (64, (48, 96)),
        (96, (40, 112)),
        (128, (32, 128)),
        (320, (32, 320)),
    ],
)
def test_rec_preprocess_uses_native_ladder_and_rgb(width, expected):
    x = np.zeros((32, width, 3), np.uint8)
    x[:, :, 2] = 255
    out = preprocess_rec(x)
    assert out.shape == (1, 3, *expected)
    assert np.array_equal(out[0, :, 0, 0], [1.0, -1.0, -1.0])


def test_det_preprocess_letterboxes_without_normalizing_padding():
    x = np.zeros((11, 20, 3), np.uint8)
    tensor, scale, content = preprocess_det(x, 128)
    assert tensor.shape == (1, 3, 96, 128)
    assert content == (70, 128)
    assert scale == (128 / 20, 70 / 11)
    assert (tensor[0, :, :70, :] < 0).all() and not tensor[0, :, 70:, :].any()


def test_det_preprocess_can_still_use_explicit_fixed_graph():
    x = np.zeros((11, 20, 3), np.uint8)
    tensor, _, content = preprocess_det(x, 384, fixed_shape=(64, 64))
    assert tensor.shape == (1, 3, 64, 64)
    assert content == (35, 64)


def test_ar_stops_on_eos_without_collapsing_repeated_digits():
    model = object.__new__(OpenOCRv2)
    model.rec_input_name = "image"
    memory = np.zeros((1, 6, 4), np.float32)
    model.rec_session = SimpleNamespace(run=lambda *_: [memory])
    model.decoder = SimpleNamespace(character=["</s>", "1", "2", "<s>", "<pad>"])
    calls = []

    class Decoder:
        def get_inputs(self):
            return [
                SimpleNamespace(name=k, shape=(1, 1, "steps", 4))
                for k in ("token", "memory", "past")
            ]

        def run(self, _out, inputs):
            i = len(calls)
            assert inputs["past"].shape[2] == i
            calls.append(inputs["token"].item())
            probs = np.array([[0.95, 0.03, 0.02] if i == 2 else [0.02, 0.95, 0.03]])
            return [probs, np.zeros((1, 1, i + 1, 4), np.float32)]

    model.ar_session = Decoder()
    text, score = model._recognize_ar(np.zeros((32, 64, 3), np.uint8), None)
    assert text == "11"
    assert score == pytest.approx(0.95)
    assert calls == [3, 1, 1]
