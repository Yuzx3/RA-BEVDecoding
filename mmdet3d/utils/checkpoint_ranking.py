# SPDX-License-Identifier: MIT

"""Framework-independent ranking logic for validation checkpoints."""

from typing import Dict, List, Tuple


def rank_topk_records(
    records: List[Dict],
    new_record: Dict,
    top_k: int,
    rule: str = "greater",
) -> Tuple[List[Dict], List[Dict]]:
    """Insert one result and return retained/dropped records."""
    if rule not in ("greater", "less"):
        raise ValueError("rule must be 'greater' or 'less'")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    merged = [
        record
        for record in records
        if int(record["epoch"]) != int(new_record["epoch"])
    ]
    merged.append(new_record)
    reverse = rule == "greater"
    merged.sort(
        key=lambda record: (float(record["score"]), -int(record["epoch"])),
        reverse=reverse,
    )
    return merged[:top_k], merged[top_k:]

