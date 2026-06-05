import unittest
from types import SimpleNamespace

from src.models.qwen_proposer import (
    normalize_qwen_candidates,
    normalize_qwen_candidates_with_diagnostics,
    parse_qwen_response,
    parse_qwen_response_with_diagnostics,
)
from src.models.qwen_yolo_proposer import (
    QwenYOLOProposer,
    non_max_suppression,
    pad_box,
    translate_detection,
)


class FakeImage:
    def __init__(self, height=100, width=100):
        self.shape = (height, width, 3)

    def __getitem__(self, key):
        y_slice, x_slice = key[:2]
        return FakeImage(y_slice.stop - y_slice.start, x_slice.stop - x_slice.start)


class StubQwen:
    def __init__(self, proposals):
        self.proposals = proposals
        self.last_raw_response = "raw qwen output"
        self.last_diagnostics = {"parse_mode": "clean_json"}

    def predict(self, image):
        return self.proposals


class StubYOLO:
    def __init__(self, crop_predictions=None, full_predictions=None):
        self.crop_predictions = crop_predictions or []
        self.full_predictions = full_predictions or []
        self.calls = []

    def predict(self, image):
        self.calls.append(image.shape[:2])
        if image.shape[:2] == (100, 100):
            return self.full_predictions
        return self.crop_predictions


def make_hybrid(qwen, yolo):
    return QwenYOLOProposer(
        qwen=qwen,
        yolo=yolo,
        cfg=SimpleNamespace(
            crop_padding_ratio=0.15,
            fallback_to_full_image=True,
            nms_iou_threshold=0.45,
        ),
    )


class GeometryTests(unittest.TestCase):
    def test_padding_clamps_to_image_bounds(self):
        self.assertEqual(pad_box([5, 10, 55, 90], 100, 100, 0.15), [0.0, 0.0, 62.5, 100.0])

    def test_translate_detection_preserves_metadata(self):
        det = translate_detection({"box": [1, 2, 11, 12], "conf": 0.8, "class_id": 0}, 10, 20)
        self.assertEqual(det["box"], [11, 22, 21, 32])
        self.assertEqual(det["conf"], 0.8)

    def test_nms_keeps_highest_confidence_overlap(self):
        dets = [
            {"box": [0, 0, 10, 10], "conf": 0.9},
            {"box": [1, 1, 11, 11], "conf": 0.5},
            {"box": [30, 30, 40, 40], "conf": 0.7},
        ]
        self.assertEqual(non_max_suppression(dets, 0.45), [dets[0], dets[2]])


class QwenParsingTests(unittest.TestCase):
    def test_parser_handles_json_fence_and_invalid_candidates(self):
        raw = 'result: {"ads": [{"bbox": [10, 10, 30, 30]}, {"bbox": ["bad", 0, 3, 4]}, {"bbox": [1, 2]}]}'
        candidates = normalize_qwen_candidates(
            parse_qwen_response(raw),
            original_size=(200, 400),
            processed_size=(100, 100),
            min_box_area=100,
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["box"], [40.0, 20.0, 120.0, 60.0])

    def test_parser_falls_back_to_bare_box(self):
        self.assertEqual(parse_qwen_response("box: [1, 2, 3, 4]"), [{"box": [1.0, 2.0, 3.0, 4.0]}])

    def test_parser_extracts_embedded_json_array(self):
        candidates, diagnostics = parse_qwen_response_with_diagnostics(
            '```json\n[{"bbox": [1, 2, 3, 4]}]\n```'
        )
        self.assertEqual(candidates, [{"bbox": [1, 2, 3, 4]}])
        self.assertEqual(diagnostics["parse_mode"], "embedded_json_array")

    def test_normalizer_accepts_qwen_bbox_2d_field(self):
        proposals, diagnostics = normalize_qwen_candidates_with_diagnostics(
            [{"bbox_2d": [10, 20, 30, 40], "confidence": 0.8}],
            original_size=(100, 100),
            processed_size=(100, 100),
            min_box_area=10,
        )
        self.assertEqual(proposals[0]["box"], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(proposals[0]["conf"], 0.8)
        self.assertEqual(diagnostics["valid_proposal_count"], 1)

    def test_normalizer_counts_rejection_reasons(self):
        candidates = [
            "not an object",
            {"bbox": [1, 2]},
            {"bbox": ["bad", 1, 2, 3]},
            {"bbox": [1, 1, 2, 2]},
        ]
        proposals, diagnostics = normalize_qwen_candidates_with_diagnostics(
            candidates,
            original_size=(100, 100),
            processed_size=(100, 100),
            min_box_area=10,
        )
        self.assertEqual(proposals, [])
        self.assertEqual(diagnostics["rejected"], {
            "not_an_object": 1,
            "malformed_box": 1,
            "non_numeric_box": 1,
            "too_small": 1,
        })


class HybridTests(unittest.TestCase):
    def test_refines_crop_and_translates_box_without_fallback(self):
        qwen = StubQwen([{"box": [20, 20, 60, 60], "conf": 1.0, "class_id": 0}])
        yolo = StubYOLO(crop_predictions=[{"box": [2, 3, 12, 13], "conf": 0.8, "class_id": 0}])
        hybrid = make_hybrid(qwen, yolo)

        dets = hybrid.predict(FakeImage())

        self.assertEqual(dets[0]["box"], [16, 17, 26, 27])
        self.assertFalse(hybrid.last_used_full_image_fallback)
        self.assertEqual(hybrid.last_qwen_raw_response, "raw qwen output")
        self.assertEqual(hybrid.last_qwen_diagnostics, {"parse_mode": "clean_json"})
        self.assertEqual(yolo.calls, [(52, 52)])

    def test_falls_back_when_qwen_returns_no_proposals(self):
        expected = [{"box": [1, 1, 10, 10], "conf": 0.7, "class_id": 0}]
        yolo = StubYOLO(full_predictions=expected)
        hybrid = make_hybrid(StubQwen([]), yolo)

        self.assertEqual(hybrid.predict(FakeImage()), expected)
        self.assertTrue(hybrid.last_used_full_image_fallback)
        self.assertEqual(yolo.calls, [(100, 100)])

    def test_falls_back_when_crop_refinement_returns_no_boxes(self):
        qwen = StubQwen([{"box": [20, 20, 60, 60], "conf": 1.0, "class_id": 0}])
        expected = [{"box": [4, 4, 14, 14], "conf": 0.6, "class_id": 0}]
        yolo = StubYOLO(full_predictions=expected)
        hybrid = make_hybrid(qwen, yolo)

        self.assertEqual(hybrid.predict(FakeImage()), expected)
        self.assertTrue(hybrid.last_used_full_image_fallback)
        self.assertEqual(yolo.calls, [(52, 52), (100, 100)])


if __name__ == "__main__":
    unittest.main()
