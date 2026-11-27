"""Relocation must prefer BRG and never hide missing retained evidence."""

import json

import pytest

import retained_paths


def test_inventory_prefers_retained_and_rejects_missing(tmp_path, monkeypatch):
    supplement = tmp_path / "docs/plans/supplements/intervention_testing"
    inventory = supplement / "artifacts/retention-20261121/path-map.json"
    inventory.parent.mkdir(parents=True)
    original = tmp_path / "old"
    original.mkdir()
    (original / "data").write_text("old")
    retained = supplement / "artifacts/study"
    retained.mkdir()
    (retained / "data").write_text("retained")
    inventory.write_text(
        json.dumps({str(original): str(retained.relative_to(tmp_path))})
    )
    monkeypatch.setattr(
        retained_paths, "__file__", str(supplement / "retained_paths.py")
    )
    assert retained_paths.retained_path(original / "data").read_text() == "retained"
    with pytest.raises(FileNotFoundError, match="Retained artifact missing"):
        retained_paths.retained_path(original / "absent")
    other = tmp_path / "unmapped"
    assert retained_paths.retained_path(other) == other


def test_no_inventory_preserves_path(tmp_path, monkeypatch):
    monkeypatch.setattr(retained_paths, "__file__", str(tmp_path / "retained_paths.py"))
    assert retained_paths.retained_path("relative-input") == retained_paths.Path(
        "relative-input"
    )
