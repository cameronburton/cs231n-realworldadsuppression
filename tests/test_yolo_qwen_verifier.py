import unittest

from src.models.yolo_qwen_verifier import parse_verifier_response, select_verified_detections


class VerifierTests(unittest.TestCase):
    def test_parse_embedded_json(self):
        approvals, diagnostics = parse_verifier_response('```json\n{"keep": [{"id": 1, "confidence": 0.8}]}\n```')
        self.assertEqual(approvals, [{"id": 1, "confidence": 0.8}])
        self.assertEqual(diagnostics["parse_mode"], "embedded_json_object")

    def test_selects_only_valid_ids(self):
        candidates = [
            {"box": [0, 0, 10, 10], "conf": 0.2, "class_id": 0},
            {"box": [10, 10, 20, 20], "conf": 0.3, "class_id": 0},
        ]
        approvals = [
            {"id": 0, "confidence": 0.4},
            {"id": 1, "confidence": 0.8, "reason": "billboard"},
            {"id": 4, "confidence": 0.9},
        ]
        kept, diagnostics = select_verified_detections(candidates, approvals)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[1]["box"], [10, 10, 20, 20])
        self.assertEqual(kept[1]["qwen_reason"], "billboard")
        self.assertEqual(diagnostics["rejected"]["unknown_id"], 1)


if __name__ == "__main__":
    unittest.main()
