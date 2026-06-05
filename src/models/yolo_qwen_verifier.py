import json
import re
from typing import Any


def parse_verifier_response(raw: str) -> tuple[list[dict], dict]:
    parsed: Any = None
    parse_mode = "none"
    try:
        parsed = json.loads(raw.strip())
        parse_mode = "clean_json"
    except (TypeError, json.JSONDecodeError):
        match = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                parse_mode = "embedded_json_object"
            except json.JSONDecodeError:
                parsed = None

    kept = parsed.get("keep", []) if isinstance(parsed, dict) else []
    if not isinstance(kept, list):
        kept = []
    return kept, {"parse_mode": parse_mode, "raw_keep_count": len(kept)}


def select_verified_detections(candidates: list[dict], approvals: list[dict]) -> tuple[list[dict], dict]:
    kept_by_id = {}
    rejected = {
        "not_an_object": 0,
        "missing_id": 0,
        "unknown_id": 0,
    }
    for approval in approvals:
        if not isinstance(approval, dict):
            rejected["not_an_object"] += 1
            continue
        try:
            candidate_id = int(approval["id"])
        except (KeyError, TypeError, ValueError):
            rejected["missing_id"] += 1
            continue
        if candidate_id < 0 or candidate_id >= len(candidates):
            rejected["unknown_id"] += 1
            continue
        kept_by_id[candidate_id] = {
            **candidates[candidate_id],
            "qwen_reason": approval.get("reason", ""),
        }
    kept = [kept_by_id[candidate_id] for candidate_id in sorted(kept_by_id)]
    return kept, {"verified_count": len(kept), "rejected": rejected}
