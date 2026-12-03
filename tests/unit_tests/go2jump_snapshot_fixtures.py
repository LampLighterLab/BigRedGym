"""Freeze historical study manifests without modifying current product sources."""

import ast
from pathlib import Path

from gym import GYM_ROOT_DIR


def freeze_legacy_jump_manifest(source_dir, tmp_path):
    """Route only the temporary snapshot's go2jump task to legacy config classes."""
    source_dir = Path(source_dir).resolve()
    assert source_dir.is_relative_to(Path(tmp_path).resolve())
    assert not source_dir.is_relative_to(Path(GYM_ROOT_DIR).resolve() / "gym")
    manifest = source_dir / "__init__.py"
    source = manifest.read_text()
    tree = ast.parse(source)
    mappings = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "task_dict" for t in node.targets)
    ]
    assert len(mappings) == 1 and isinstance(mappings[0], ast.Dict)
    entries = [
        value
        for key, value in zip(mappings[0].keys, mappings[0].values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "go2jump"
    ]
    assert len(entries) == 1
    entry = entries[0]
    # AST columns are byte offsets: splice only the mapping value, not the file.
    lines = source.encode().splitlines(keepends=True)
    start = sum(map(len, lines[: entry.lineno - 1])) + entry.col_offset
    end = sum(map(len, lines[: entry.end_lineno - 1])) + entry.end_col_offset
    manifest.write_bytes(
        source.encode()[:start]
        + b'["Go2Jump", "Go2JumpCfg", "Go2JumpRunnerCfg"]'
        + source.encode()[end:]
    )
