"""OpenOCRv2 detection and CTC/AR recognition with ONNX Runtime only."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .execution_provider import create_inference_session
from .model_loader import download_model_file
from .ocr_box_nms import keep_ocr_box_indices
from .ppocr import CTCDecoder, OCRResult, _validate_bgr_image, crop_and_get_perspective

OPENOCR_REPO_ID = "bukuroo/OpenOCRv2-ONNX"
OPENOCR_REVISION = "11e9f0a12ac3db2d1744444105972db42a1ad7ef"
DET_STRIDE = 4
DET_MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
DET_STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
REC_SIZES = [(64, 64), (96, 48), (112, 40), (128, 32)]


def preprocess_rec(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    ratio = min(20, max(1, round(width / height)))
    size = REC_SIZES[ratio - 1] if ratio <= 4 else (32 * ratio, 32)
    rgb = Image.fromarray(image[:, :, ::-1]).resize(size, Image.Resampling.BICUBIC)
    data = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray((data[None] / 255 - 0.5) / 0.5)


def preprocess_det(
    image: np.ndarray, size: int, *, fixed_shape: tuple[int, int] | None = None
):
    """Resize the long edge and pad only to the next stride-aligned shape."""
    h, w = image.shape[:2]
    factor = size / max(h, w)
    if fixed_shape is not None:
        factor = min(fixed_shape[0] / h, fixed_shape[1] / w)
    rw, rh = max(1, round(w * factor)), max(1, round(h * factor))
    rgb = Image.fromarray(image[:, :, ::-1]).resize((rw, rh), Image.Resampling.BILINEAR)
    canvas_h, canvas_w = fixed_shape or (((rh + 31) // 32) * 32, ((rw + 31) // 32) * 32)
    tensor = np.zeros((1, 3, canvas_h, canvas_w), np.float32)
    tensor[0, :, :rh, :rw] = (
        np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) - DET_MEAN[:, None, None]
    ) / DET_STD[:, None, None]
    return tensor, (rw / w, rh / h), (rh, rw)


def decode_detection(outputs, image_shape, scale, content_shape, iou_threshold):
    dense, sparse, coefficients, basis = outputs
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))  # noqa: E731
    confidence = (sigmoid(dense) * sigmoid(sparse))[0, 0]
    rh, rw = content_shape
    confidence[(rh + DET_STRIDE - 1) // DET_STRIDE :, :] = 0
    confidence[:, (rw + DET_STRIDE - 1) // DET_STRIDE :] = 0
    ys, xs = np.nonzero(confidence > 0.20)
    order = np.argsort(-confidence[ys, xs], kind="stable")[:2000]
    ys, xs = ys[order], xs[order]
    if not len(xs):
        return []
    polygons = (coefficients[0][:, ys, xs].T @ basis).reshape(len(xs), -1, 2)
    polygons += np.stack([xs, ys], axis=-1)[:, None, :]
    polygons *= DET_STRIDE
    h, w = image_shape
    boxes, scores = [], []
    for points, score in zip(polygons, confidence[ys, xs]):
        if not np.isfinite(points).all() or np.min(np.ptp(points, axis=0)) < 4:
            continue
        points /= scale
        points = np.clip(points, (0, 0), (w - 1, h - 1)).astype(np.float32)
        rect = cv2.minAreaRect(points)
        if min(rect[1]) < 2:
            continue
        corners = cv2.boxPoints(rect)
        corners = corners[np.argsort(corners[:, 0], kind="stable")]
        left = corners[:2][np.argsort(corners[:2, 1], kind="stable")]
        right = corners[2:][np.argsort(corners[2:, 1], kind="stable")]
        quad = np.clip([left[0], right[0], right[1], left[1]], (0, 0), (w - 1, h - 1))
        rounded = np.rint(quad).astype(np.int32)
        if cv2.contourArea(rounded) > 0:
            boxes.append(rounded)
            scores.append(float(score))
    keep = keep_ocr_box_indices(boxes, scores, iou_threshold)
    keep.sort(key=lambda i: (boxes[i][0, 1], boxes[i][0, 0]))
    return [boxes[i].tolist() for i in keep]


class OpenOCRVocabulary(CTCDecoder):
    """Load the exact token IDs from the upstream variant's JSON vocabulary."""

    def __init__(self, path, characters_path, new_area_names):
        self.character = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(self.character, list) or not all(
            isinstance(value, str) for value in self.character
        ):
            raise ValueError("invalid OpenOCRv2 vocabulary")
        self._load_filters(characters_path, new_area_names)


class OpenOCRv2:
    def __init__(
        self,
        det_model_path=None,
        rec_model_path=None,
        *,
        decoder_path=None,
        dict_path=None,
        characters_path,
        new_area_names=None,
        mode="ctc",
        iou_threshold=0.30,
        det_target_size=384,
        providers=None,
        cache_dir=None,
        revision=OPENOCR_REVISION,
        local_files_only=False,
    ):
        if mode not in {"ctc", "ar"}:
            raise ValueError("OpenOCRv2 mode must be 'ctc' or 'ar'")
        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be in (0, 1]")
        if (
            isinstance(det_target_size, bool)
            or not isinstance(det_target_size, int)
            or det_target_size < 32
        ):
            raise ValueError("det_target_size must be an integer >= 32")
        self.mode = mode
        self.iou_threshold = iou_threshold

        def resolve(path, filename):
            return (
                Path(path)
                if path is not None
                else download_model_file(
                    filename,
                    repo_id=OPENOCR_REPO_ID,
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=local_files_only,
                )
            )

        def session(path, filename):
            return create_inference_session(
                resolve(path, filename), providers=providers
            )

        self.det_session = session(det_model_path, "openocrv2_det_dynamic.onnx")
        det_input = self.det_session.get_inputs()[0]
        self.det_input_name = det_input.name
        height, width = det_input.shape[-2:]
        if isinstance(height, int) != isinstance(width, int):
            raise ValueError(
                "OpenOCRv2 detector must have both spatial axes fixed or both dynamic"
            )
        self.det_fixed_shape = (height, width) if isinstance(height, int) else None
        self.det_target_size = det_target_size
        self.rec_session = session(
            rec_model_path,
            "openocrv2_rec_ctc.onnx"
            if mode == "ctc"
            else "openocrv2_rec_ar_encoder.onnx",
        )
        self.rec_input_name = self.rec_session.get_inputs()[0].name
        self.decoder = OpenOCRVocabulary(
            resolve(dict_path, f"openocrv2_{mode}_characters.json"),
            characters_path,
            new_area_names,
        )
        if mode == "ar":
            self.ar_session = session(decoder_path, "openocrv2_rec_ar_decoder.onnx")

    def ctc_probabilities(self, crop):
        return self.rec_session.run(None, {self.rec_input_name: preprocess_rec(crop)})[
            0
        ]

    def recognize_crop(self, crop, filters: Iterable[str] | None = None):
        if min(crop.shape[:2]) < 2:
            return "", 0.0
        if self.mode == "ctc":
            return self.decoder.decode(self.ctc_probabilities(crop), filters=filters)
        return self._recognize_ar(crop, filters)

    def _recognize_ar(self, crop, filters):
        memory = self.rec_session.run(
            None, {self.rec_input_name: preprocess_rec(crop)}
        )[0]
        inputs = self.ar_session.get_inputs()
        output = []
        scores = []
        token = len(self.decoder.character) - 2
        mask = None
        if filters is not None:
            mask = np.zeros(token, dtype=bool)
            mask[0] = True
            for name in filters:
                mask |= self.decoder.filter_masks[name][:token]
        caches = [
            np.zeros((1, spec.shape[1], 0, spec.shape[3]), np.float32)
            for spec in inputs[2:]
        ]
        for _ in range(200):
            values = [np.array([[token]], np.int64), memory, *caches]
            probs, *caches = self.ar_session.run(
                None,
                {spec.name: value for spec, value in zip(inputs, values, strict=True)},
            )
            row = probs[0]
            token = int(
                np.argmax(row if mask is None else np.where(mask, row, -np.inf))
            )
            if token == 0:
                break
            output.append(self.decoder.character[token])
            scores.append(float(row[token]))
        return "".join(output), float(np.mean(scores)) if scores else 0.0

    def __call__(self, image):
        _validate_bgr_image(image)
        tensor, scale, content = preprocess_det(
            image, self.det_target_size, fixed_shape=self.det_fixed_shape
        )
        outputs = self.det_session.run(None, {self.det_input_name: tensor})
        boxes = decode_detection(
            outputs, image.shape[:2], scale, content, self.iou_threshold
        )
        results = [
            self.recognize_crop(
                crop_and_get_perspective(image, box), filters=self.decoder.FILTER_NAMES
            )
            for box in boxes
        ]
        return OCRResult(
            image, boxes, [score for _, score in results], [text for text, _ in results]
        )
