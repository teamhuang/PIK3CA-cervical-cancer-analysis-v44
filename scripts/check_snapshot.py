from pathlib import Path
import hashlib, json
root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'script_sha256.json').read_text(encoding='utf8'))
for name, expected in manifest.items():
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit('Checksum mismatch: ' + name)
    if name.endswith('.py'):
        compile(data, name, 'exec')
print('Verified', len(manifest), 'files')
