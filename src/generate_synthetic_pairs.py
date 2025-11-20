#!/usr/bin/env python3
import os
import random
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# -------- CONFIG --------
IMG_SIZE = 64
FONT_SIZE = 40
NUM_TRAIN = 4000  # per class
NUM_VAL = 1000    # per class
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"

# Point to a real .ttf font on your system
# Example on Ubuntu: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def ensure_dirs():
    for split in ["train", "val"]:
        for cls in ["clean", "overlap"]:
            d = DATA_DIR / split / cls
            d.mkdir(parents=True, exist_ok=True)


def draw_pair(clean: bool) -> Image.Image:
    """Draw two characters either overlapped (clean=False) or with normal spacing (clean=True)."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)  # black background
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

    c1 = random.choice(CHARS)
    c2 = random.choice(CHARS)

    # Measure size
    bbox1 = draw.textbbox((0, 0), c1, font=font)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    bbox2 = draw.textbbox((0, 0), c2, font=font)
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]

    # Center baseline roughly around mid-height
    baseline_y = IMG_SIZE // 2 - FONT_SIZE // 3

    if clean:
        # Put characters with margin so they don't overlap
        gap = random.randint(4, 10)  # min distance
        total_width = w1 + w2 + gap
        start_x = (IMG_SIZE - total_width) // 2
        x1 = start_x
        x2 = x1 + w1 + gap
    else:
        # Overlap them intentionally by negative gap
        overlap_amount = random.randint(4, min(w1, w2) - 1)
        total_width = w1 + w2 - overlap_amount
        start_x = (IMG_SIZE - total_width) // 2
        x1 = start_x
        x2 = x1 + w1 - overlap_amount

    # small random jitter vertical
    jitter1 = random.randint(-2, 2)
    jitter2 = random.randint(-2, 2)

    draw.text((x1, baseline_y + jitter1), c1, fill=255, font=font)
    draw.text((x2, baseline_y + jitter2), c2, fill=255, font=font)

    # optional small rotation noise
    if random.random() < 0.3:
        angle = random.uniform(-4, 4)
        img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)

    return img


def generate_split(split: str, n_per_class: int):
    for i in tqdm(range(n_per_class), desc=f"{split} clean"):
        img = draw_pair(clean=True)
        out_path = DATA_DIR / split / "clean" / f"{split}_clean_{i:05d}.png"
        img.save(out_path)

    for i in tqdm(range(n_per_class), desc=f"{split} overlap"):
        img = draw_pair(clean=False)
        out_path = DATA_DIR / split / "overlap" / f"{split}_overlap_{i:05d}.png"
        img.save(out_path)


def main():
    ensure_dirs()
    print("Generating synthetic dataset...")
    generate_split("train", NUM_TRAIN)
    generate_split("val", NUM_VAL)
    print("Done.")


if __name__ == "__main__":
    main()
