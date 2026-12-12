"""Thin Kaggle runner for the V5 DINOv3 feature extraction (the package does the work).

Inputs: ngtrungh2005/alce-v5-feature-source (code + work list + prediction boxes, no GT),
ngtrungh2005/alce-v4-dinov3-weights, solesensei/solesensei_bdd100k. Every source file is
checked against its sha256 before use. SHARD / LIMIT / TIME_LIMIT_HOURS are set per kernel.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

SHARD = "1/1"
LIMIT = 0
TIME_LIMIT_HOURS = 8.5

root = Path("/kaggle/input")


def find(name: str, depth: int = 4) -> Path:
    """First path called `name` within `depth` levels (never walks the image folders)."""
    level = [root]
    for _ in range(depth):
        for folder in level:
            if (folder / name).exists():
                return folder / name
        level = [
            child
            for folder in level
            for child in folder.iterdir()
            if child.is_dir() and child.name not in ("images", "labels")
        ]
    raise FileNotFoundError(name)


manifest_path = find("v5_feature_source_manifest.json")
source = manifest_path.parent
manifest = json.loads(manifest_path.read_text())
ARCHIVE = "alce_v5_source.zip"
for name, expected in manifest["sha256"].items():
    if name == ARCHIVE and not (source / name).exists():
        continue  # Kaggle unpacks uploaded zip archives; checked by tree hash below
    with open(source / name, "rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise RuntimeError(f"stale or corrupt source file {name}")
print("source", manifest["git_commit"], manifest["images"], "images")


def tree_hash(folder: Path) -> str:
    """sha256 over sorted (relative path, file sha256): compare with the local archive."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


code = Path("/tmp/alce-v5")
if (source / ARCHIVE).exists():
    with zipfile.ZipFile(source / ARCHIVE) as package:
        package.extractall(code)
else:
    shutil.copytree(source / ARCHIVE.removesuffix(".zip"), code, dirs_exist_ok=True)
print("code tree hash", tree_hash(code))
weights = find("model.safetensors").parent

# the manifest stores the Kaggle path used when the data was prepared; follow the current mount
import pandas as pd  # noqa: E402

first_path = pd.read_parquet(source / "work_list.parquet")["path"].iloc[0]
prefix_from = prefix_to = ""
if not Path(first_path).is_file():
    marker = "solesensei_bdd100k"
    prefix_from = first_path[: first_path.index(marker) + len(marker)]
    prefix_to = str(find(marker))
    if not Path(prefix_to + first_path[len(prefix_from) :]).is_file():
        raise RuntimeError(f"images not found under {prefix_to}")
    print("image prefix", prefix_from, "->", prefix_to)

import transformers  # noqa: E402

print("transformers", transformers.__version__)
if tuple(int(part) for part in transformers.__version__.split(".")[:2]) < (4, 56):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.56"], check=True)

environment = dict(os.environ) | {"PYTHONPATH": str(code / "src"), "HF_HUB_OFFLINE": "1"}
command = [
    sys.executable,
    "-m",
    "alce.object_errors.feature_extraction",
    "--source",
    str(source),
    "--output",
    "/kaggle/working/features",
    "--weights-directory",
    str(weights),
    "--shard",
    SHARD,
    "--limit",
    str(LIMIT),
    "--time-limit-hours",
    str(TIME_LIMIT_HOURS),
]
if prefix_from:
    command += ["--path-prefix-from", prefix_from, "--path-prefix-to", prefix_to]
subprocess.run(command, cwd=code, env=environment, check=True)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run(["du", "-sh", "/kaggle/working/features"], check=False)
