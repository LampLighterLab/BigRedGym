"""Resolve historical /tmp inputs to the ignored BRG artifact inventory."""

import json
from pathlib import Path


def retained_path(value):
    path = Path(value)
    inventory = Path(__file__).parent / "artifacts/retention-20261121/path-map.json"
    if not inventory.exists():
        return path
    mapping = json.loads(inventory.read_text())
    for source, target in sorted(mapping.items(), key=lambda pair: -len(pair[0])):
        try:
            suffix = path.relative_to(source)
        except ValueError:
            continue
        retained = Path(__file__).resolve().parents[4] / target / suffix
        if not retained.exists():
            raise FileNotFoundError(f"Retained artifact missing: {retained}")
        return retained
    return path
