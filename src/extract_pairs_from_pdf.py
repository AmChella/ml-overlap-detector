#!/usr/bin/env python3
import fitz
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# CONFIG
OUT_DIR = Path("data/raw")
OUT_DIR.mkdir(exist_ok=True)
PATCH_SIZE = 64        # Will resize to 64×64
DPI = 300              # Higher DPI -> sharper glyphs

def save_patch(img, path):
    img = img.convert("L")        # grayscale
    img = img.resize((PATCH_SIZE, PATCH_SIZE))
    img.save(path)

def extract_pairs(pdf_path):
    doc = fitz.open(pdf_path)
    base = OUT_DIR / Path(pdf_path).stem
    base.mkdir(exist_ok=True)

    patch_id = 0

    for page in tqdm(doc, desc=f"Processing {pdf_path}"):
        # Render page at high resolution
        mat = fitz.Matrix(DPI/72, DPI/72)
        pix = page.get_pixmap(matrix=mat)
        page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        blocks = page.get_text("rawdict")["blocks"]

        for block in blocks:
            if block["type"] != 0:  # Not text
                continue

            for line in block["lines"]:
                chars = []
                for span in line["spans"]:
                    for ch in span.get("chars", []):
                        chars.append(ch)

                # Pair consecutive characters
                for i in range(len(chars) - 1):
                    c1 = chars[i]
                    c2 = chars[i + 1]

                    bbox1 = c1["bbox"]
                    bbox2 = c2["bbox"]

                    # Merge bounding boxes
                    x0 = min(bbox1[0], bbox2[0])
                    y0 = min(bbox1[1], bbox2[1])
                    x1 = max(bbox1[2], bbox2[2])
                    y1 = max(bbox1[3], bbox2[3])

                    # Expand margin
                    margin = 2
                    x0 -= margin
                    y0 -= margin
                    x1 += margin
                    y1 += margin

                    # Crop patch
                    patch = page_img.crop((x0, y0, x1, y1))

                    # Save
                    out_path = base / f"{Path(pdf_path).stem}_{patch_id:06d}.png"
                    save_patch(patch, out_path)
                    patch_id += 1

    print(f"Extracted {patch_id} patches.")

def main():
    extract_pairs("pdfs/ACTROP_107866.pdf")

if __name__ == "__main__":
    main()
