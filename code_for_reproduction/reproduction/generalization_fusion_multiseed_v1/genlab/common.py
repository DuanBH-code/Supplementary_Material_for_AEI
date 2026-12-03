"""Paths and identities are rooted in this portable directory, never its parent."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs' / '.matplotlib'))
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '1')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def append(path, row):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def protocol():
    return read(ROOT / 'configs/protocol.json')


def safe_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', name):
        raise ValueError('Identifiers allow 1–96 letters, digits, underscores and hyphens only.')
    return name


def identity():
    return {'protocol_sha256': sha(ROOT / 'configs/protocol.json'),
            'package_sha256': sha(ROOT / 'PACKAGE_MANIFEST.json')}


def verify_package():
    manifest = read(ROOT / 'PACKAGE_MANIFEST.json')
    for name, expected in manifest['files'].items():
        p = ROOT / name
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f'Package input missing or changed: {name}')
    return identity()


def runtime():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Use Python 3.12 for this experiment.')
    versions = {}
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        if not line or line.startswith('#'): continue
        name, expected = line.split('==')
        version = importlib.metadata.version(name)
        if version.split('+')[0] != expected:
            raise RuntimeError(f'{name}: expected {expected}, got {version}')
        versions[name] = version
    return {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(),
            'hostname': socket.gethostname(), 'packages': versions, 'device': 'cpu', 'threads': 1}


def run_path(run_id):
    return ROOT / 'outputs' / protocol()['version'] / safe_name(run_id)


def create_run(run_id=None, purpose='formal'):
    verify_package()
    run_id = safe_name(run_id or ('run_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:10]))
    path = run_path(run_id)
    meta = path / 'run.json'
    if meta.exists():
        old = read(meta)
        if old['identity'] != identity() or old['purpose'] != purpose:
            raise ValueError('Existing run has a different protocol, package or purpose.')
    else:
        path.mkdir(parents=True, exist_ok=True)
        write(meta, {'run_id': run_id, 'purpose': purpose, 'identity': identity(),
                     'runtime': runtime(), 'created_at': time.time()})
    return path


def checkpoint_hashes(directory):
    return {p.name: sha(p) for p in Path(directory).iterdir() if p.is_file() and p.suffix in ['.pt', '.zip']}
