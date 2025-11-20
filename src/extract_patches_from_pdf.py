#!/usr/bin/env python3
import fitz  # PyMuPDF
from pathlib import Path
from PIL import Image, ImageOps
from tqdm import tqdm

# ========== CONFIG ==========
DPI = 300                 # render resolution
PATCH_SIZE = 64           # final resize for ML input
MARGIN = 3                # expand bbox before trimming
MODE = "pair"             # "char" or "pair"
OUT_ROOT = Path("data/raw")  # root output folder
# ============================


def pil_from_pixmap(pix):
    """Convert PyMuPDF pixmap to PIL Image."""
    if pix.alpha:
        mode = "RGBA"
    else:
        mode = "RGB"
    return Image.frombytes(mode, [pix.width, pix.height], pix.samples)


def trim_image(img, bg_is_white=False):
    """
    Auto-trim empty borders using non-background pixels.
    Works for black-on-white or white-on-black text.
    """
    # convert to grayscale
    g = img.convert("L")

    if bg_is_white:
        # If background is white, we keep dark pixels
        # So we don't invert
        # Make almost-white pixels to white
        # and let getbbox find non-white region
        # (optional threshold)
        pass
    # For black text on white or dark background,
    # easiest: invert so text becomes bright (non-zero)
    inv = ImageOps.invert(g)
    bbox = inv.getbbox()
    if bbox:
        return img.crop(bbox)
    return img


def normalize_patch(img, size=PATCH_SIZE):
    """Convert to grayscale, trim, and resize."""
    trimmed = trim_image(img)
    g = trimmed.convert("L")
    resized = g.resize((size, size), resample=Image.BILINEAR)
    return resized


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def extract_char_patches_from_pdf(pdf_path: str):
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    out_dir = OUT_ROOT / pdf_path.stem / "chars"
    ensure_dir(out_dir)

    mat = fitz.Matrix(DPI / 72, DPI / 72)
    patch_id = 0

    for page in tqdm(doc, desc=f"Pages (chars) {pdf_path.name}"):
        pix = page.get_pixmap(matrix=mat)
        page_img = pil_from_pixmap(pix)

        raw = page.get_text("rawdict")

        for block in raw["blocks"]:
            if block["type"] != 0:
                continue  # skip non-text

            for line in block["lines"]:
                for span in line["spans"]:
                    for ch in span.get("chars", []):
                        bbox = ch["bbox"]  # (x0,y0,x1,y1)

                        x0 = bbox[0] - MARGIN
                        y0 = bbox[1] - MARGIN
                        x1 = bbox[2] + MARGIN
                        y1 = bbox[3] + MARGIN

                        # clip to page
                        x0 = max(0, x0)
                        y0 = max(0, y0)
                        x1 = min(pix.width, x1)
                        y1 = min(pix.height, y1)

                        patch = page_img.crop((x0, y0, x1, y1))
                        patch = normalize_patch(patch)

                        char_val = ch.get("c", "")
                        safe_char = char_val if char_val.isprintable() else "_"
                        out_name = f"p{page.number+1:03d}_{patch_id:06d}_{safe_char}.png"
                        patch.save(out_dir / out_name)
                        patch_id += 1

    doc.close()
    print(f"[chars] Saved {patch_id} patches to {out_dir}")


def extract_pair_patches_from_pdf(pdf_path: str):
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    out_dir = OUT_ROOT / pdf_path.stem / "pairs"
    ensure_dir(out_dir)

    mat = fitz.Matrix(DPI / 72, DPI / 72)
    patch_id = 0

    for page in tqdm(doc, desc=f"Pages (pairs) {pdf_path.name}"):
        pix = page.get_pixmap(matrix=mat)
        page_img = pil_from_pixmap(pix)

        raw = page.get_text("rawdict")

        for block in raw["blocks"]:
            if block["type"] != 0:
                continue  # non-text

            for line in block["lines"]:
                chars = []
                for span in line["spans"]:
                    for ch in span.get("chars", []):
                        chars.append(ch)

                # neighbor pairs
                for i in range(len(chars) - 1):
                    c1 = chars[i]
                    c2 = chars[i + 1]
                    bbox1 = c1["bbox"]
                    bbox2 = c2["bbox"]

                    # union bbox of both chars
                    x0 = min(bbox1[0], bbox2[0]) - MARGIN
                    y0 = min(bbox1[1], bbox2[1]) - MARGIN
                    x1 = max(bbox1[2], bbox2[2]) + MARGIN
                    y1 = max(bbox1[3], bbox2[3]) + MARGIN

                    # clip to page
                    x0 = max(0, x0)
                    y0 = max(0, y0)
                    x1 = min(pix.width, x1)
                    y1 = min(pix.height, y1)

                    patch = page_img.crop((x0, y0, x1, y1))
                    patch = normalize_patch(patch)

                    c1_val = c1.get("c", "")
                    c2_val = c2.get("c", "")
                    def safe(c): return c if (c and c.isprintable() and c not in "./\\:") else "_"
                    out_name = (
                        f"p{page.number+1:03d}_{patch_id:06d}_"
                        f"{safe(c1_val)}{safe(c2_val)}.png"
                    )
                    patch.save(out_dir / out_name)
                    patch_id += 1

    doc.close()
    print(f"[pairs] Saved {patch_id} patches to {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument(
        "--mode",
        choices=["char", "pair"],
        default=MODE,
        help="Extraction mode: single characters or pairs",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DPI,
        help="Rendering DPI (higher = sharper glyphs)"
    )
    args = parser.parse_args()

    # override DPI if provided
    DPI = args.dpi

    if args.mode == "char":
        extract_char_patches_from_pdf(args.pdf)
    else:
        extract_pair_patches_from_pdf(args.pdf)
