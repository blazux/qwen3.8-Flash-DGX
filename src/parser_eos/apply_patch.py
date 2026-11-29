"""Apply the stripped-EOS parser repair to exactly the reviewed scanner source."""
import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def apply(path):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    if digest == manifest['patched_source_sha256']:
        print('Stripped-EOS parser fix already applied')
        return
    if digest != manifest['upstream_source_sha256']:
        raise SystemExit('Scanner source differs from reviewed source; refusing to patch')
    patch = (root / 'stripped-eos.patch').read_bytes()
    if hashlib.sha256(patch).hexdigest() != manifest['patch_sha256']:
        raise SystemExit('Patch hash differs from reviewed patch; refusing to patch')
    # Patch a temporary tree and validate everything before writing the target.
    with tempfile.TemporaryDirectory(prefix='qwen-eos-patch-') as tmp:
        temporary = Path(tmp) / manifest['target']
        temporary.parent.mkdir(parents=True)
        temporary.write_bytes(original)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1'],
                       input=patch, cwd=tmp, check=True, capture_output=True)
        changed = temporary.read_bytes()
        ast.parse(changed)
        if hashlib.sha256(changed).hexdigest() != manifest['patched_source_sha256']:
            raise SystemExit('Patched scanner hash mismatch; original left untouched')
    path.write_bytes(changed)
    print('Stripped-EOS parser fix applied; sampling and EOS stopping unchanged')


if __name__ == '__main__':
    apply(Path(sys.argv[1]))
