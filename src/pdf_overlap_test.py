#!/usr/bin/env python3
import fitz  # PyMuPDF
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm

# =============================
#   CNN MODEL (same as train)
# =============================

class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =============================
#       TRANSFORM
# =============================

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])


# =============================
#   LOAD MODEL
# =============================

def load_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device)
    model = SmallCNN()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


# =============================
#   MAKE IMAGE FROM PDF CHAR
# =============================

def render_pair(c1, c2, font, clean=True, img_size=64):
    """
    Renders a pair of tokens using PIL into a synthetic-like 64x64 image.
    This *matches the training pipeline*.
    """
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)

    bbox1 = draw.textbbox((0, 0), c1, font=font)
    bbox2 = draw.textbbox((0, 0), c2, font=font)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]

    baseline = img_size // 2 - 16

    if clean:
        gap = 8
        total_w = w1 + w2 + gap
        x1 = (img_size - total_w) // 2
        x2 = x1 + w1 + gap
    else:
        # For testing PDF, always treat as clean spacing
        # Overlap decision is made by the model
        gap = 8
        total_w = w1 + w2 + gap
        x1 = (img_size - total_w) // 2
        x2 = x1 + w1 + gap

    draw.text((x1, baseline), c1, font=font, fill=255)
    draw.text((x2, baseline), c2, font=font, fill=255)

    return img


# =============================
#      PDF INFERENCE LOGIC
# =============================

def analyze_pdf(pdf_path, model_path, font_path, thresh=0.85):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(model_path, device)
    font = ImageFont.truetype(font_path, 38)

    doc = fitz.open(pdf_path)
    results = []

    for page in tqdm(doc, desc="Scanning PDF Pages"):
        data = page.get_text("rawdict")

        for block in data["blocks"]:
            if block["type"] != 0:
                continue

            for line in block["lines"]:
                chars = []

                # collect characters
                for span in line["spans"]:
                    for ch in span.get("chars", []):
                        chars.append(ch)

                # predict pairwise overlap
                for i in range(len(chars) - 1):
                    c1 = chars[i]["c"]
                    c2 = chars[i+1]["c"]

                    # render pair image
                    img = render_pair(c1, c2, font)
                    x = transform(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[0]
                        pred = torch.argmax(probs).item()
                        score = probs[pred].item()

                    if pred == 1 and score >= thresh:
                        # overlap detected by ML
                        bbox = (
                            min(chars[i]["bbox"][0], chars[i+1]["bbox"][0]),
                            min(chars[i]["bbox"][1], chars[i+1]["bbox"][1]),
                            max(chars[i]["bbox"][2], chars[i+1]["bbox"][2]),
                            max(chars[i]["bbox"][3], chars[i+1]["bbox"][3]),
                        )

                        results.append({
                            "page": page.number + 1,
                            "pair": f"{c1}{c2}",
                            "chars": (c1, c2),
                            "bbox": bbox,
                            "score": float(score),
                        })

    return results


# =============================
#        MAIN ENTRY
# =============================

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="PDF file path")
    parser.add_argument("--model", required=True, help="best_pair_classifier.pt")
    parser.add_argument("--font", required=True, help="A .ttf font path (like DejaVuSans)")
    parser.add_argument("--thresh", type=float, default=0.85, help="Confidence threshold")
    args = parser.parse_args()

    res = analyze_pdf(args.pdf, args.model, args.font, args.thresh)

    print("\n=== OVERLAP RESULTS ===")
    for r in res:
        print(f"Page {r['page']} | chars={r['pair']} | score={r['score']:.3f} | bbox={r['bbox']}")

    print(f"\nTotal overlaps detected: {len(res)}")

    # Save JSON
    out_path = Path(args.pdf).stem + "_overlaps.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    print("Saved results to:", out_path)
