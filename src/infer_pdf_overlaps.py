#!/usr/bin/env python3
import argparse
from pathlib import Path

import fitz  # PyMuPDF
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best_pair_classifier.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Same model as in training
class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = SmallCNN(num_classes=len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, checkpoint["classes"]


TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


def crop_pair_patch(pix, bbox1, bbox2):
    """
    pix: fitz.Pixmap of full page
    bbox1, bbox2: (x0, y0, x1, y1) in page coordinates
    returns PIL Image patch covering both chars with a small margin.
    """
    x0 = min(bbox1[0], bbox2[0])
    y0 = min(bbox1[1], bbox2[1])
    x1 = max(bbox1[2], bbox2[2])
    y1 = max(bbox1[3], bbox2[3])

    # Expand a little margin
    margin = 1.0
    x0 -= margin
    y0 -= margin
    x1 += margin
    y1 += margin

    # Clip to page rect
    x0 = max(x0, 0)
    y0 = max(y0, 0)
    x1 = min(x1, pix.width)
    y1 = min(y1, pix.height)

    # PyMuPDF Pixmap -> PIL
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    patch = img.crop((x0, y0, x1, y1))
    return patch


def predict_overlap(model, patch):
    with torch.no_grad():
        t = TRANSFORM(patch).unsqueeze(0).to(DEVICE)  # [1,1,64,64]
        logits = model(t)
        probs = torch.softmax(logits, dim=1)
        score_overlap = probs[0, 1].item()
        pred = int(probs.argmax(dim=1).item())
        return pred, score_overlap   # pred=1 -> overlap, 0 -> clean


def iter_char_pairs(page, pix, model, classes, score_threshold=0.8):
    """
    Yields suspected overlapping pairs:
    (page_number, char1, char2, bbox_union, score_overlap)
    """
    raw = page.get_text("rawdict")
    suspects = []

    for block in raw["blocks"]:
        if block["type"] != 0:  # text block
            continue
        for line in block["lines"]:
            spans = line["spans"]
            # group chars across spans in order
            chars = []
            for sp in spans:
                for ch in sp.get("chars", []):
                    # ch has fields: c, bbox, ...
                    chars.append(ch)
            # neighbor pairs
            for i in range(len(chars) - 1):
                c1 = chars[i]
                c2 = chars[i + 1]
                bbox1 = c1["bbox"]
                bbox2 = c2["bbox"]

                # optional fast filter: only check pairs whose bbox intersects or very close
                # horizontal distance
                gap = c2["bbox"][0] - c1["bbox"][2]
                if gap > 5:  # clearly separated, skip
                    continue

                patch = crop_pair_patch(pix, bbox1, bbox2)
                pred, score = predict_overlap(model, patch)
                if pred == 1 and score >= score_threshold:
                    union_bbox = (
                        min(bbox1[0], bbox2[0]),
                        min(bbox1[1], bbox2[1]),
                        max(bbox1[2], bbox2[2]),
                        max(bbox1[3], bbox2[3]),
                    )
                    suspects.append(
                        (page.number, c1["c"], c2["c"], union_bbox, score)
                    )
    return suspects


def analyze_pdf(pdf_path, score_threshold=0.8, dpi=300):
    model, classes = load_model()
    doc = fitz.open(pdf_path)
    all_suspects = []

    for page in tqdm(doc, desc="Pages"):
        # Render page to high-res pixmap for accurate glyph shapes
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        suspects = iter_char_pairs(page, pix, model, classes, score_threshold)
        all_suspects.extend(suspects)

    doc.close()
    return all_suspects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=str, help="Path to pdf file")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="Probability threshold for overlap")
    args = parser.parse_args()

    suspects = analyze_pdf(args.pdf, score_threshold=args.threshold)

    if not suspects:
        print("No strong overlap suspicions found.")
        return

    print("Possible overlapping character pairs:")
    for page_num, c1, c2, bbox, score in suspects:
        print(
            f"Page {page_num+1:3d} | '{c1}' + '{c2}' | "
            f"bbox={tuple(round(v, 2) for v in bbox)} | score={score:.3f}"
        )


if __name__ == "__main__":
    main()
