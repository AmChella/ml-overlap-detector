#!/usr/bin/env python3
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm

# ========== CHARACTER SETS ==========

ASCII = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PUNCT = r"""!@#$%^&*()_+-=[]{};':",./<>?\\|"""
LIGATURES = ["fi", "fl", "ffi", "ffl", "ff"]

DIACRITICS = (
    "áàäâãåčćçďéěèëêíìïîñńóòöôõřšśťúùüûýžż"
    "ÁÀÄÂÃÅČĆÇĎÉĚÈËÊÍÌÏÎÑŃÓÒÖÔÕŘŠŚŤÚÙÜÛÝŽŻ"
)

MATH_SYMBOLS = "±×÷=≠≈≤≥∞∫∂√∑∏πµθλΩ"
SUPERS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼"
SUBS =   "₀₁₂₃₄₅₆₇₈₉₊₋₌"
ENG_SYMBOLS = "°µΩɸ∆∇στηβγδ"

CHEM_MOLS = [
    "H₂O", "CO₂", "NH₃", "H₂SO₄", "CH₃COOH",
    "NaCl", "KCl", "NaOH", "HCl", "C₆H₁₂O₆"
]

# Single-token pool for PAIRS
CHAR_POOL = (
    list(ASCII) +
    list(PUNCT) +
    list(DIACRITICS) +
    list(MATH_SYMBOLS) +
    list(SUPERS) +
    list(SUBS) +
    list(ENG_SYMBOLS) +
    LIGATURES +
    CHEM_MOLS
)

# ========== CONFIG ==========

IMG_SIZE = 64
FONT_SIZE = 42

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]

PAIR_TRAIN_COUNT = 5000   # per class
PAIR_VAL_COUNT   = 1000   # per class
LINE_TRAIN_COUNT = 5000   # per class
LINE_VAL_COUNT   = 1000   # per class

BLUR_PROB = 0.25
NOISE_PROB = 0.25

ROOT_DIR = Path("synthetic_modeA")

# =============================


def random_font():
    return ImageFont.truetype(random.choice(FONTS), FONT_SIZE)


def add_noise(img, n_points=30):
    px = img.load()
    w, h = img.size
    for _ in range(n_points):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        px[x, y] = 255
    return img


# ---------- EXPRESSION GENERATORS ----------

def random_simple_token():
    """Random token for PAIR dataset."""
    # Sometimes return a single char, sometimes a multi-char token
    if random.random() < 0.75:
        return random.choice(CHAR_POOL)
    else:
        # tiny math-like mini-expression
        a = random.choice("xyzabc")
        b = random.choice("xyzabc")
        op = random.choice(["+", "-", "*", "/", "="])
        sup = random.choice(SUPERS)
        return f"{a}{sup}{op}{b}"


def random_math_expr():
    """Generate a small math expression as a single string."""
    # Hard-coded templates using unicode super/sub + symbols
    templates = [
        "x² + y²",
        "a² + b² = c²",
        "∫₀^∞ e⁻ˣ dx",
        "Σᵢ i²",
        "f(x) = x² + 3x + 2",
        "lim f(x) = 0",
        "√(x² + y²)",
        "πr²",
        "E = mc²",
        "sinθ + cosθ",
    ]
    return random.choice(templates)


def random_chem_expr():
    """Generate a simple chemical equation."""
    mol1 = random.choice(CHEM_MOLS)
    mol2 = random.choice(CHEM_MOLS)
    mol3 = random.choice(CHEM_MOLS)
    coeffs = ["", "2", "3"]
    c1 = random.choice(coeffs)
    c2 = random.choice(coeffs)
    c3 = random.choice(coeffs)
    arrow = random.choice(["→", "⇌", "↔"])
    # States sometimes appended
    states = ["", "(s)", "(l)", "(g)", "(aq)"]
    s1 = random.choice(states)
    s2 = random.choice(states)
    s3 = random.choice(states)
    return f"{c1}{mol1}{s1} + {c2}{mol2}{s2} {arrow} {c3}{mol3}{s3}"


def random_engineering_expr():
    """Generate a small engineering/physics equation."""
    templates = [
        "σ = F/A",
        "τ = r × F",
        "P = V·I",
        "Q = mc∆T",
        "V = I·R",
        "ω = 2πf",
        "ε = ∆L/L₀",
        "∇·E = ρ/ε₀",
        "W = F·d",
        "P = F·v",
    ]
    return random.choice(templates)


def random_line_expr():
    """Randomly choose math, chem or engineering whole-line expression."""
    r = random.random()
    if r < 0.4:
        return random_math_expr()
    elif r < 0.7:
        return random_chem_expr()
    else:
        return random_engineering_expr()


# ---------- DRAW FUNCTIONS ----------

def draw_pair(clean=True):
    """Draw a pair image (two tokens) labeled clean or overlap."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    draw = ImageDraw.Draw(img)
    font = random_font()

    c1 = random_simple_token()
    c2 = random_simple_token()

    bbox1 = font.getbbox(c1)
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    bbox2 = font.getbbox(c2)
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]

    baseline = IMG_SIZE // 2 - FONT_SIZE // 3

    if clean:
        gap = random.randint(4, 12)
        total_w = w1 + w2 + gap
        x1 = (IMG_SIZE - total_w) // 2
        x2 = x1 + w1 + gap
    else:
        # make them overlap horizontally
        # ensure some minimum width
        minw = max(8, min(w1, w2))
        overlap_px = random.randint(6, minw - 1)
        total_w = w1 + w2 - overlap_px
        x1 = (IMG_SIZE - total_w) // 2
        x2 = x1 + w1 - overlap_px

    jitter1 = random.randint(-3, 3)
    jitter2 = random.randint(-3, 3)

    draw.text((x1, baseline + jitter1), c1, font=font, fill=255)
    draw.text((x2, baseline + jitter2), c2, font=font, fill=255)

    # Rotation, blur, noise
    if random.random() < 0.25:
        img = img.rotate(random.uniform(-5, 5), expand=False, fillcolor=0)
    if random.random() < BLUR_PROB:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    if random.random() < NOISE_PROB:
        img = add_noise(img)

    return img


def draw_line(clean=True):
    """
    Draw a full equation line (math/chem/eng).
    clean=True  => normal rendering
    clean=False => introduce artificial overlap by double-drawing
    """
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    draw = ImageDraw.Draw(img)
    font = random_font()

    text = random_line_expr()
    bbox = font.getbbox(text)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(0, (IMG_SIZE - w) // 2)
    baseline = IMG_SIZE // 2 - FONT_SIZE // 3

    if clean:
        draw.text((x, baseline), text, font=font, fill=255)
    else:
        # draw twice with slight offset to create overlaps/jitter
        jitter_y = random.randint(-2, 2)
        dx = random.randint(1, 3)
        draw.text((x, baseline), text, font=font, fill=255)
        draw.text((x - dx, baseline + jitter_y), text, font=font, fill=255)

    if random.random() < 0.25:
        img = img.rotate(random.uniform(-4, 4), expand=False, fillcolor=0)
    if random.random() < BLUR_PROB:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    if random.random() < NOISE_PROB:
        img = add_noise(img)

    return img


# ---------- DATASET CREATORS ----------

def create_pair_set(split: str, count: int):
    clean_dir = ROOT_DIR / "pair" / split / "clean"
    overlap_dir = ROOT_DIR / "pair" / split / "overlap"
    clean_dir.mkdir(parents=True, exist_ok=True)
    overlap_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(count), desc=f"pair-{split} clean"):
        img = draw_pair(clean=True)
        img.save(clean_dir / f"pair_{split}_clean_{i:05d}.png")

    for i in tqdm(range(count), desc=f"pair-{split} overlap"):
        img = draw_pair(clean=False)
        img.save(overlap_dir / f"pair_{split}_overlap_{i:05d}.png")


def create_line_set(split: str, count: int):
    clean_dir = ROOT_DIR / "line" / split / "clean"
    overlap_dir = ROOT_DIR / "line" / split / "overlap"
    clean_dir.mkdir(parents=True, exist_ok=True)
    overlap_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(count), desc=f"line-{split} clean"):
        img = draw_line(clean=True)
        img.save(clean_dir / f"line_{split}_clean_{i:05d}.png")

    for i in tqdm(range(count), desc=f"line-{split} overlap"):
        img = draw_line(clean=False)
        img.save(overlap_dir / f"line_{split}_overlap_{i:05d}.png")


def main():
    print("Generating PAIR dataset...")
    create_pair_set("train", PAIR_TRAIN_COUNT)
    create_pair_set("val", PAIR_VAL_COUNT)

    print("Generating LINE dataset...")
    create_line_set("train", LINE_TRAIN_COUNT)
    create_line_set("val", LINE_VAL_COUNT)

    print("Done. Data in:", ROOT_DIR)


if __name__ == "__main__":
    main()
