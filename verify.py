import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description="Verify the Zero-Dollar-InifX-V1-Base release before starting SGLang.")
parser.add_argument("--sha256", action="store_true", help="Also hash all weight shards (about 422 GB of reads).")
args = parser.parse_args()
root = Path(__file__).absolute().parent
spec = json.loads((root / "accord.json").read_text())
manifest = json.loads((root / "weights-manifest.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
shards = set(index.values())
if len(shards) != 124 or shards != {n for n in manifest["files"] if n.endswith(".safetensors")}:
    raise SystemExit("The weight index does not match the pinned manifest.")
for name, info in manifest["files"].items():
    path = root / name
    if not path.is_file() or path.stat().st_size != info["size"]:
        raise SystemExit(f"Missing or incomplete file: {name}")
    if args.sha256 or name not in shards:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != info["sha256"]:
            raise SystemExit(f"File digest mismatch: {name}")
for name, digest in spec["runtime_sha256"].items():
    if hashlib.sha256((root / "runtime" / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Runtime digest mismatch: {name}")
print("Zero-Dollar-InifX-V1-Base release OK. Checked runtime, metadata and 124 shard " + ("hashes." if args.sha256 else "sizes."))
