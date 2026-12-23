"""Verify distributed files and archive members with Python's standard library."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    if not __debug__:
        raise SystemExit("Verification requires assertions. Disable -O, -OO and PYTHONOPTIMIZE.")
    manifest = json.loads((ROOT / "SHA256_MANIFEST.json").read_text())
    for name, digest in manifest.items():
        p = ROOT / name
        assert p.is_file() and sha(p.read_bytes()) == digest, name
    count = 0
    for folder in ("inputs", "calibration_inputs"):
        for path in (ROOT / folder).glob("*.zip"):
            with zipfile.ZipFile(path) as archive:
                members = json.loads(archive.read("SHA256_MANIFEST.json"))
                assert archive.testzip() is None
                assert set(archive.namelist()) == set(members) | {"SHA256_MANIFEST.json"}
                for name, digest in members.items():
                    assert sha(archive.read(name)) == digest, (path, name)
            count += 1
    print(f"Verified {len(manifest)} files and {count} source archives.")

if __name__ == "__main__":
    main()
