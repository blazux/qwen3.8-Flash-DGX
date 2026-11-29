"""Patch provenance, idempotence and fail-closed application."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / 'src/parser_eos'
spec = importlib.util.spec_from_file_location('apply_stripped_eos', ROOT / 'apply_patch.py')
MODULE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MODULE)


def test_reviewed_source_is_patched_and_idempotent(tmp_path):
    target = tmp_path / 'scanner.py'
    source = Path(os.environ['VLLM_SCANNER_BASELINE']).read_bytes()
    target.write_bytes(source)
    MODULE.apply(target)
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    assert hashlib.sha256(target.read_bytes()).hexdigest() == manifest['patched_source_sha256']
    before = target.read_bytes()
    MODULE.apply(target)
    assert target.read_bytes() == before


def test_unreviewed_source_is_left_untouched(tmp_path):
    target = tmp_path / 'scanner.py'
    target.write_bytes(b'# upstream drift\n')
    with pytest.raises(SystemExit, match='differs'):
        MODULE.apply(target)
    assert target.read_bytes() == b'# upstream drift\n'
