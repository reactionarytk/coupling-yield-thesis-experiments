"""Verify read-back packages and the restored tree without loading any pickle."""
from pathlib import Path
import hashlib
import json
import os

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    spec = json.loads(Path('recovery_manifest.json').read_text())
    if digest(Path('protocol.json')) != spec['protocol_sha256']:
        raise ValueError('SCAY protocol changed')
    archives = Path(os.environ['TOP']) / 'private/scay_read'
    for item in spec['archives']:
        path = archives / item['archive']
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError('Archive mismatch ' + path.name)
    root = Path(os.environ['SCAY'])
    files = {p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file()}
    code = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if len(files) != spec['unique_files'] or code != spec['tree_hash']:
        raise ValueError('Restored SCAY file set or contents changed')
    print('PASS', len(spec['archives']), 'archives,', len(files), 'files')

if __name__ == '__main__':
    main()
