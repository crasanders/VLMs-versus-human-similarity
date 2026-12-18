"""Extract one feature vector per rock at each residual block and at the encoder output."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from importlib import metadata
import json
from pathlib import Path
import re
import time

from .models import BLOCKS, IMAGES, digest, image_hashes

WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text())
CLASSIFIERS = {
    "tv_rn50": ("resnet50", "ResNet50_Weights.IMAGENET1K_V1"),
    "tv_rn101": ("resnet101", "ResNet101_Weights.IMAGENET1K_V1"),
    "tv_b32": ("vit_b_32", "ViT_B_32_Weights.IMAGENET1K_V1"),
    "tv_l16": ("vit_l_16", "ViT_L_16_Weights.IMAGENET1K_V1"),
    "tv_h14": ("vit_h_14", "ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1"),
}
CLIP = {
    "clip_rn50": ("RN50", "openai"),
    "clip_rn101": ("RN101", "openai"),
    "clip_b32": ("ViT-B-32", "openai"),
    "clip_l14": ("ViT-L-14", "openai"),
    "clip_h14": ("ViT-H-14-378-quickgelu", "dfn5b"),
    "clip_eva": ("EVA02-E-14-plus", "laion2b_s9b_b144k"),
}


def verify_weights(path, expected):
    if not digest(path).startswith(expected):
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")


def load_encoder(model_id):
    import torch
    import torchvision.models as tv

    if model_id in CLASSIFIERS:
        name, checkpoint = CLASSIFIERS[model_id]
        weights = tv.get_weight(checkpoint)
        # Torchvision checks the hash on download but trusts previously cached files.
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if cached.exists():
            verify_weights(cached, cached.stem.rsplit("-", 1)[1])
        model = tv.get_model(name, weights=weights)
        if hasattr(model, "fc"):
            model.fc = torch.nn.Identity()
            description = "Global average of last ResNet residual block, before classifier."
        else:
            model.heads = torch.nn.Identity()
            description = "CLS after encoder LayerNorm, before classifier."
        return model, weights.transforms(), checkpoint, weights.url, description

    from huggingface_hub import hf_hub_download

    spec = WEIGHTS["dino_l16" if model_id == "dino_l16_patch" else model_id]
    path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])
    verify_weights(path, spec["sha256"])
    if model_id in CLIP:
        import open_clip

        name, tag = CLIP[model_id]
        # A local checkpoint path needs the preprocessing settings of the training tag.
        cfg = open_clip.get_pretrained_cfg(name, tag)
        model, _, preprocess = open_clip.create_model_and_transforms(
            name, pretrained=path, device="cpu",
            image_mean=cfg["mean"], image_std=cfg["std"],
            image_interpolation=cfg["interpolation"], image_resize_mode=cfg["resize_mode"],
        )
        description = "OpenCLIP image tower output (pre L2-normalization)."
        return model.visual, preprocess, f"{name}/{tag}", {**cfg, **spec}, description

    import timm

    patch_mean = model_id == "dino_l16_patch"
    model = timm.create_model(
        spec["repo"].split("/")[1], checkpoint_path=path, pretrained=False,
        global_pool="avg" if patch_mean else "token", num_classes=0,
    )
    # Meta stores RoPE periods in bfloat16. Match this precision in the timm conversion.
    model.rope.periods.copy_(model.rope.periods.to(torch.bfloat16).float())
    preprocess = timm.data.create_transform(
        **timm.data.resolve_model_data_config(model), is_training=False
    )
    description = (
        "Mean of patch tokens after final LayerNorm; CLS and registers excluded."
        if patch_mean
        else "CLS token after final LayerNorm (Meta x_norm_clstoken); registers and patches excluded."
    )
    return model, preprocess, spec["repo"], spec, description


def residual_blocks(encoder, model_id):
    if model_id == "dino_7b16":
        return []
    if hasattr(encoder, "layer1"):
        return [
            (f"layer{s}.{b}", layer, "spatial_mean")
            for s in range(1, 5)
            for b, layer in enumerate(getattr(encoder, f"layer{s}"))
        ]
    if hasattr(encoder, "encoder"):
        blocks, prefix = encoder.encoder.layers, "encoder.layers"
    elif hasattr(encoder, "transformer"):
        blocks, prefix = encoder.transformer.resblocks, "transformer.resblocks"
        if not encoder.transformer.batch_first:
            raise ValueError("Expected batch-first CLIP transformer blocks")
    elif hasattr(encoder, "trunk"):
        blocks, prefix = encoder.trunk.blocks, "trunk.blocks"
    else:
        blocks, prefix = encoder.blocks, "blocks"
    pooling = "CLS"
    if model_id == "dino_l16_patch":
        if encoder.num_prefix_tokens != 5:
            raise ValueError("Expected a class token and four register tokens")
        pooling = "patch_mean"
    return [(f"{prefix}.{name}", block, pooling) for name, block in blocks.named_children()]


def extract(model_id, hashes, out, device, batch_size):
    import numpy as np
    from PIL import Image
    import torch

    start = time.monotonic()
    encoder, transform, checkpoint, source, description = load_encoder(model_id)
    encoder.eval().to(device)
    blocks = residual_blocks(encoder, model_id)
    if len(blocks) != BLOCKS[model_id]:
        raise ValueError(f"{model_id}: expected {BLOCKS[model_id]} blocks, got {len(blocks)}")
    features = defaultdict(list)
    layers = {}

    def collect(key, pooling, _module, _inputs, output):
        if pooling == "spatial_mean":
            selected = output.mean(dim=(2, 3))
        elif pooling == "patch_mean":
            selected = output[:, encoder.num_prefix_tokens:, :].mean(dim=1)
        else:
            selected = output[:, 0, :]
        # On CPU a view of the class token would retain every patch in the batch.
        features[key].append(selected.detach().float().cpu().numpy().copy())

    def read_image(name):
        with Image.open(IMAGES / name) as image:
            return transform(image.convert("RGB"))

    names = list(hashes)
    with ExitStack() as hooks, torch.inference_mode():
        for n, (name, block, pooling) in enumerate(blocks, 1):
            key = f"L{n:02d}"
            handle = block.register_forward_hook(partial(collect, key, pooling))
            hooks.callback(handle.remove)
            layers[key] = {"module": name, "pool": pooling}
        for i in range(0, len(names), batch_size):
            images = [read_image(name) for name in names[i:i + batch_size]]
            final = encoder(torch.stack(images).to(device))
            features["final"].append(final.float().cpu().numpy())

    layers["final"] = {"module": "model output", "pool": description}
    arrays = {key: np.concatenate(parts) for key, parts in features.items()}
    if arrays.keys() != layers.keys() or any(
        a.ndim != 2 or a.shape[0] != 360 or not np.isfinite(a).all() for a in arrays.values()
    ):
        raise ValueError(f"{model_id}: invalid or missing image features")
    manifest = {
        "model_id": model_id,
        "checkpoint": checkpoint,
        "weight_source": source,
        "preprocessing": re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(transform)),
        "image_names": names,
        "image_sha256": list(hashes.values()),
        "layers": layers,
        "dimensions": {k: a.shape[1] for k, a in arrays.items()},
        "dtype": "float32",
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "tf32": False,
        "package_versions": {
            p: metadata.version(p)
            for p in ["torch", "torchvision", "timm", "open_clip_torch", "pillow"]
        },
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    np.savez_compressed(out / f"{model_id}.npz", **arrays)
    (out / f"{model_id}.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models", default="all", help="all or a comma-separated subset of " + ", ".join(BLOCKS)
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Defaults to CUDA when available")
    parser.add_argument("--batch-size", type=int, help="Override the per-model batch size")
    args = parser.parse_args()
    ids = list(BLOCKS) if args.models == "all" else [s.strip() for s in args.models.split(",")]
    if len(ids) != len(set(ids)) or not set(ids) <= set(BLOCKS):
        parser.error("Each model ID must be valid and listed only once")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    hashes = image_hashes()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    for model_id in ids:
        batch_size = 4 if model_id in ("tv_h14", "clip_eva", "dino_7b16") else 12
        print(f"Extracting {model_id} on {device}", flush=True)
        extract(model_id, hashes, args.out, device, args.batch_size or batch_size)


if __name__ == "__main__":
    main()
