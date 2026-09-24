"""Recover interrupted publication under the CLI's exclusive process lock.

An array/checkpoint without its commit receipt is untrusted, even if its payload
looks well formed. Retain it separately and recompute; never adopt orphan bytes.
"""
from pathlib import Path
from .source import sha
from .features import feature_path


def quarantine_uncommitted(payload, receipt, output):
    payload, receipt, output = Path(payload), Path(receipt), Path(output)
    if receipt.exists():
        if not payload.exists():
            raise ValueError('committed payload is missing: '+str(payload))
        return None
    if not payload.exists():
        return None
    checksum = sha(payload)
    folder = output/'uncommitted'; folder.mkdir(exist_ok=True)
    base = payload.stem+'-'+checksum[:16]
    n = 0
    destination = folder/(base+payload.suffix)
    while destination.exists():
        n += 1; destination = folder/(base+'-'+str(n)+payload.suffix)
    payload.rename(destination)
    return dict(original=str(payload), quarantined=str(destination), sha256=checksum)


def recover_features(output, records):
    recovered = []
    completed = any((Path(output)/name).exists() for name in ('FEATURES.json', 'MEMORY_MANIFEST.json', 'AUDIT.json'))
    for record in records:
        path = feature_path(output, record['record_id'])
        if completed and (not path.exists() or not path.with_suffix('.json').exists()):
            raise ValueError('completed feature cache is damaged; recovery refused: '+str(path))
        result = quarantine_uncommitted(path, path.with_suffix('.json'), output)
        if result:
            recovered.append(result)
    return recovered
