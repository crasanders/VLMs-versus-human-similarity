"""Convert frozen features into pairwise distances in rock table order."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from rocklib.loaders import N_ROCKS, load_rock_table
from .models import BLOCKS, IMAGE_SHA256, MDS_SPACES, digest, image_hashes


def layer_names(model):
    return [f"L{i:02}" for i in range(1, BLOCKS[model] + 1)] + ["final"]


def feature_distances(model, source, dimensions, order):
    layers = layer_names(model)
    if set(source.files) != set(layers):
        raise ValueError(f"Unexpected layers for {model}")
    distances, norms = {}, []
    for key in layers:
        vectors = source[key]
        if vectors.shape != (N_ROCKS, dimensions[key]):
            raise ValueError(f"Invalid feature shape for {model} {key}")
        x = vectors[order].astype(np.float64)
        length = np.linalg.norm(x, axis=1)
        if not np.isfinite(length).all() or np.any(length == 0):
            raise ValueError(f"Invalid feature vector in {model} {key}")
        norms.append(length)
        dtype = np.float64 if (model, key) in MDS_SPACES.values() else np.float32
        distances[key] = pdist(x).astype(dtype)
    return distances, norms


def build_cache(features, out):
    ids, _, _ = load_rock_table([])
    hashes = image_hashes()
    filenames = [f"{rock}.jpg" for rock in ids]
    if set(filenames) != hashes.keys():
        raise ValueError("The stimulus images do not match the rock table.")
    out.mkdir(exist_ok=True, parents=True)
    manifest = {"image_sha256": IMAGE_SHA256, "models": {}}
    for model in BLOCKS:
        meta = json.loads((features / f"{model}.json").read_text())
        names = meta["image_names"]
        if (meta["model_id"] != model or len(names) != N_ROCKS
                or dict(zip(names, meta["image_sha256"], strict=True)) != hashes):
            raise ValueError(f"Image or model mismatch for {model}")
        indices = {name: i for i, name in enumerate(names)}
        order = [indices[name] for name in filenames]
        with np.load(features / f"{model}.npz", allow_pickle=False) as source:
            distances, norms = feature_distances(model, source, meta["dimensions"], order)
        path = out / f"{model}.npz"
        np.savez_compressed(path, ids=ids, norms=norms, **distances)
        manifest["models"][model] = {
            "checkpoint": meta["checkpoint"],
            "preprocessing": re.sub(r" at 0x[0-9a-fA-F]+>", ">", meta["preprocessing"]),
            "readout": meta["layers"]["final"]["pool"],
            "sha256": digest(path),
        }
        print(model, len(distances), "representations", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_cache(directory, ids):
    """Yield Euclidean distances and lengths, one representation at a time."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["image_sha256"] != IMAGE_SHA256 or set(manifest["models"]) != set(BLOCKS):
        raise ValueError("Unexpected model or image set in the distance cache")
    for model in BLOCKS:
        path = directory / f"{model}.npz"
        if digest(path) != manifest["models"][model]["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        layers = layer_names(model)
        with np.load(path, allow_pickle=False) as data:
            if data["ids"].tolist() != ids or set(data.files) != {"ids", "norms", *layers}:
                raise ValueError(f"Image order or layer mismatch for {model}")
            norms = data["norms"]
            if (norms.shape != (len(layers), N_ROCKS) or not np.isfinite(norms).all()
                    or (norms <= 0).any()):
                raise ValueError(f"Invalid norms in {model}")
            for layer, lengths in zip(layers, norms, strict=True):
                d = data[layer].astype(np.float64)
                if (d.shape != (N_ROCKS * (N_ROCKS - 1) // 2,) or not np.isfinite(d).all()
                        or d.min() < 0 or np.ptp(d) == 0):
                    raise ValueError(f"Invalid distances for {model} {layer}")
                yield model, layer, d, lengths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_cache(args.features, args.out)
