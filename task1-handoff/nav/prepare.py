import argparse
import hashlib
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZipFile

from .backends import BUILD, MODEL_ID, MODEL_REVISION, MODEL_SHA256, ROOT
from .core import write_json
from .grounding import OwlViT
from .tasks import EB_REVISION


CACHE = ROOT / ".runtime"
THOR_NAME = f"thor-Linux64-{BUILD}"
THOR_SHA256 = "4712a43a510d1f4e50a388958d046acd31a87f1c9d8d5ed116f73dc4b17265ad"
EB_SHA256 = "6b575621a6b15e90e1040dd86d661a5e1ee70134f42fd7f3d61706347449c55a"
EB_URL = f"https://raw.githubusercontent.com/EmbodiedBench/EmbodiedBench/{EB_REVISION}/embodiedbench/envs/eb_navigation/datasets/base.json"
MODEL_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
               "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "model.safetensors")
OWLVIT_FILES = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
                "special_tokens_map.json", "merges.txt", "vocab.json", "model.safetensors")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, path, expected=None):
    if path.is_file() and (expected is None or sha256(path) == expected):
        return {"source": url, "bytes": path.stat().st_size, "download_seconds": None, "cached": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    started = perf_counter()
    try:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--connect-timeout", "15", "--speed-limit", "1024", "--speed-time", "30",
                        "--continue-at", "-", "--output", str(partial), url], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"could not download {path.name} from {url}; retry to resume the partial file") from exc
    if expected and sha256(partial) != expected:
        raise RuntimeError(f"invalid SHA256 for {partial}")
    partial.replace(path)
    return {"source": url, "bytes": path.stat().st_size,
            "download_seconds": perf_counter() - started, "cached": False}


def extract(archive):
    releases = Path.home() / ".ai2thor" / "releases"
    release = releases / THOR_NAME
    if (release / THOR_NAME).is_file():
        return None
    started = perf_counter()
    staging = releases / (THOR_NAME + ".extracting")
    staging.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as bundle:
        bundle.extractall(staging)
    binary = staging / THOR_NAME
    binary.chmod(0o755)
    staging.rename(release)
    return perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description="Cache the pinned navigation assets")
    parser.add_argument("--hf-endpoint", default="https://huggingface.co")
    parser.add_argument("--thor-archive", type=Path)
    parser.add_argument("--owlvit-only", action="store_true", help="prepare only the optional grounding model")
    args = parser.parse_args()
    if args.owlvit_only:
        source = f"{args.hf_endpoint.rstrip('/')}/{OwlViT.model_id}/resolve/{OwlViT.revision}"
        for file in OWLVIT_FILES:
            expected = OwlViT.weights_sha256 if file == "model.safetensors" else None
            fetch(f"{source}/{file}", CACHE / "owlvit" / file, expected)
        return
    timings = {"eb_base": fetch(EB_URL, CACHE / "eb-base.json", EB_SHA256), "model_files": {}}
    for file in MODEL_FILES:
        timings["model_files"][file] = fetch(
            f"{args.hf_endpoint.rstrip('/')}/{MODEL_ID}/resolve/{MODEL_REVISION}/{file}",
            CACHE / "smol" / file, MODEL_SHA256 if file == "model.safetensors" else None,
        )
    archive = args.thor_archive or CACHE / f"{THOR_NAME}.zip"
    if args.thor_archive:
        if sha256(archive) != THOR_SHA256:
            raise RuntimeError("local archive does not match the pinned AI2-THOR build")
    else:
        timings["thor_archive"] = fetch(f"https://ai2-thor-public.s3.amazonaws.com/builds/{THOR_NAME}.zip",
                                        archive, THOR_SHA256)
    timings["thor_extract_seconds"] = extract(archive)
    write_json(CACHE / "prepare-timings.json", timings)


if __name__ == "__main__":
    main()
