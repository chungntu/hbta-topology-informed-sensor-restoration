"""Download or reuse the versioned input archive and check every required file."""
from pathlib import Path
import hashlib
import json
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://github.com/chungntu/hbta-topology-informed-sensor-restoration/"
       "releases/download/v1.0.0/hbta-inputs.zip")
MANIFEST = json.loads((ROOT / "verification/inputs.json").read_text(encoding="utf8"))


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def main():
    missing = {name: sha for name, sha in MANIFEST["files"].items()
               if not valid(ROOT / name, sha)}
    if missing:
        archive = ROOT / "data/hbta-inputs.zip"
        archive.parent.mkdir(exist_ok=True)
        if not valid(archive, MANIFEST["archive"]):
            tmp = archive.with_suffix(".part")
            print("Downloading HBTA inputs (215 MB)...", flush=True)
            with urllib.request.urlopen(URL, timeout=180) as source, tmp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if not valid(tmp, MANIFEST["archive"]):
                raise ValueError("Archive checksum mismatch. Retry the download.")
            tmp.replace(archive)
        with zipfile.ZipFile(archive) as z:
            for name, sha in missing.items():
                target = ROOT / name
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".part")
                with z.open(name) as source, tmp.open("wb") as out:
                    shutil.copyfileobj(source, out)
                if not valid(tmp, sha):
                    raise ValueError(f"Checksum mismatch for {name}")
                tmp.replace(target)
    print("Verified all seven inputs.")


if __name__ == "__main__":
    main()
