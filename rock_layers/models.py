"""Image encoders, VLMs and canonical input images for the rock study."""

import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
IMAGES = Path(__file__).resolve().parents[1] / "data" / "360 Rocks"
IMAGE_SHA256 = "bede4b475f01652ecab80717aba1024c83f111eadc5c25c20667a5ec56f5a0d7"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_hashes():
    """Verify the study JPEGs and return their checksums in filename order."""
    hashes = {p.name: digest(p) for p in sorted(IMAGES.glob("*.jpg"))}
    records = "".join(f"{name} {sha}\n" for name, sha in hashes.items())
    if len(hashes) != 360 or hashlib.sha256(records.encode()).hexdigest() != IMAGE_SHA256:
        raise ValueError("Expected the 360 study JPEGs with their original names and contents")
    return hashes


BLOCKS = {
    "tv_rn50": 16, "tv_rn101": 33, "tv_b32": 12, "tv_l16": 24, "tv_h14": 32,
    "clip_rn50": 16, "clip_rn101": 33, "clip_b32": 12, "clip_l14": 24,
    "clip_h14": 32, "clip_eva": 64,
    "dino_l16": 24, "dino_l16_patch": 24, "dino_7b16": 0,
}

MDS_SPACES = {
    "dino_l16": ("dino_l16", "final"),
    "dino_7b16": ("dino_7b16", "final"),
    "tv_h14:L17": ("tv_h14", "L17"),
}

# Display name, family and total parameter count.
FAMILIES = {
    'tv_rn50': ('ResNet-50 (vision classifier)', 'Vision classifier (ResNet)', 25.6e6),
    'tv_rn101': ('ResNet-101 (vision classifier)', 'Vision classifier (ResNet)', 44.5e6),
    'tv_b32': ('ViT-B/32 (vision classifier)', 'Vision classifier (ViT)', 88.2e6),
    'tv_l16': ('ViT-L/16 (vision classifier)', 'Vision classifier (ViT)', 304.3e6),
    'tv_h14': ('ViT-H/14 (vision classifier)', 'Vision classifier (ViT)', 633.5e6),
    'clip_rn50': ('CLIP RN50', 'CLIP (ResNet backbone)', 102e6),
    'clip_rn101': ('CLIP RN101', 'CLIP (ResNet backbone)', 120e6),
    'clip_b32': ('CLIP ViT-B/32', 'CLIP (ViT backbone)', 151e6),
    'clip_l14': ('CLIP ViT-L/14', 'CLIP (ViT backbone)', 428e6),
    'clip_h14': ('CLIP ViT-H/14', 'CLIP (ViT backbone)', 986e6),
    'clip_eva': ('CLIP EVA02-E/14-plus', 'CLIP (ViT backbone)', 5e9),
    'dino_l16': ('DINOv3 ViT-L/16', 'DINOv3', 303079424),
    'dino_l16_patch': ('DINOv3 ViT-L/16 (patch mean)', 'DINOv3 sensitivity', 303079424),
    'dino_7b16': ('DINOv3 ViT-7B/16', 'DINOv3', 6716030976),
}

# Display name, parameter count and directory under output/vlm_360, if present.
VLMS = {
    'llama4_17b': ('Llama-4-Scout-109B/17B', 109e9, 'llama4_scout_360'),
    'qwen2_5vl_72b': ('Qwen2.5-VL-72B', 72e9, 'qwen2_5vl_72b_360'),
    'qwen2_5vl_32b': ('Qwen2.5-VL-32B', 32e9, ''),
    'qwen2_5vl_7b': ('Qwen2.5-VL-7B', 7e9, ''),
    'qwen2_5vl_3b': ('Qwen2.5-VL-3B', 3e9, ''),
    'gemma3_27b': ('Gemma-3-27B', 27e9, 'gemma3_27b_360'),
    'gemma3_12b': ('Gemma-3-12B', 12e9, ''),
    'gemma3_4b': ('Gemma-3-4B', 4e9, ''),
}
