"""Bind installed executable implementations, beyond checkpoint weight hashes."""
from __future__ import annotations
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

from .source import sha, write_json

PACKAGES = {'chronos': 'chronos-forecasting', 'torch': 'torch', 'numpy': 'numpy',
            'transformers': 'transformers', 'safetensors': 'safetensors', 'tokenizers': 'tokenizers'}


def runtime_identity(repo_root, output):
    root, output = Path(repo_root), Path(output)
    files, versions = {}, {}
    for module, distribution in PACKAGES.items():
        package = importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)
        folder = Path(package.__file__).resolve().parent
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.so', '.dylib', '.pyd'):
                files[str(path)] = sha(path)
    validator = root/'scripts/qwen_impact_protocol.py'
    files[str(validator)] = sha(validator)
    # The initial extraction was already running when the independent review
    # requested this extra receipt. Require every additionally pinned source to
    # predate its INPUTS receipt; record the timing explicitly, never backdate it.
    inputs = output/'INPUTS.json'
    preexisting = None
    if inputs.exists():
        preexisting = all(Path(p).stat().st_mtime_ns <= inputs.stat().st_mtime_ns for p in files)
        if not preexisting:
            raise ValueError('runtime code changed since feature preparation began')
    return dict(schema='fixed-memory-runtime-v1', python=sys.version, executable=sys.executable,
        platform=platform.platform(), versions=versions, file_pins=files,
        code_predates_feature_inputs=preexisting,
        initial_receipt_timing='after_initial_extraction_before_training' if inputs.exists() else 'before_extraction')


def bind_runtime(output, identity):
    path = Path(output)/'RUNTIME.json'
    if path.exists():
        saved = json.loads(path.read_text())
        # Initial receipt timing is historical metadata, not changing identity.
        current = {k: v for k, v in identity.items() if k not in ('initial_receipt_timing', 'code_predates_feature_inputs')}
        previous = {k: v for k, v in saved.items() if k not in ('initial_receipt_timing', 'code_predates_feature_inputs')}
        if previous != current:
            raise ValueError('runtime code/version drift; use a separately prepared component')
        return saved
    write_json(path, identity)
    return identity


def guard_runtime(repo_root, output):
    return bind_runtime(output, runtime_identity(repo_root, output))
