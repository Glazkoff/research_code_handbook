#!/usr/bin/env python3
"""Render a 2x2 decision-capture figure (precision vs review budget) with Pillow."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(ROOT / "results" / "decision_capture.csv")))
BUD = (0.05, 0.10, 0.20, 0.30, 0.40)
COLORS = {"baseline": (30, 30, 30), "minicheck": (31, 119, 180),
          "alignscore": (44, 160, 44), "factcg": (255, 127, 14)}
LABELS = {"baseline": "baseline", "minicheck": "MiniCheck",
          "alignscore": "AlignScore", "factcg": "FactCG"}

W, H = 1500, 1130
PANEL_W, PANEL_H = 610, 380
X0, Y0 = 90, 80
GAPX, GAPY = 90, 100
YMIN, YMAX = 0.40, 0.88

try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
except Exception:
    font = small = title_font = ImageFont.load_default()


def series(corpus, base, arm, col):
    out = []
    probe = "minicheck" if arm == "baseline" else arm
    for b in BUD:
        r = [x for x in rows if x["corpus"] == corpus and x["baseline"] == base
             and x["arm"] == probe and abs(float(x["budget"]) - b) < 1e-9][0]
        out.append((b, float(r[col])))
    return out


img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
d.text((X0, 24), "A19 · share of unsupported summaries among reviewed (precision at review budget)",
       fill=(20, 20, 20), font=title_font)

panels = [("xlsum", "numeric"), ("wikilingua", "numeric"),
          ("xlsum", "modernbert"), ("wikilingua", "modernbert")]
for i, (corpus, base) in enumerate(panels):
    px = X0 + (i % 2) * (PANEL_W + GAPX)
    py = Y0 + (i // 2) * (PANEL_H + GAPY) + 40
    # frame
    d.rectangle([px, py, px + PANEL_W, py + PANEL_H], outline=(120, 120, 120), width=1)
    # grid + y ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = YMIN + frac * (YMAX - YMIN)
        yy = py + PANEL_H - frac * PANEL_H
        d.line([px, yy, px + PANEL_W, yy], fill=(225, 225, 225))
        d.text((px - 62, yy - 9), f"{yv*100:.0f}%", fill=(80, 80, 80), font=small)
    # x ticks
    for b in BUD:
        xx = px + (b - BUD[0]) / (BUD[-1] - BUD[0]) * PANEL_W
        d.text((xx - 12, py + PANEL_H + 6), f"{int(b*100)}%", fill=(80, 80, 80), font=small)
    d.text((px + PANEL_W // 2 - 40, py + PANEL_H + 32), "review budget", fill=(60, 60, 60), font=small)
    d.text((px + 8, py + 6), f"{corpus} · {'numeric cues' if base == 'numeric' else 'ModernBERT stack'}",
           fill=(20, 20, 20), font=font)

    def xy(b, v):
        return (px + (b - BUD[0]) / (BUD[-1] - BUD[0]) * PANEL_W,
                py + PANEL_H - (v - YMIN) / (YMAX - YMIN) * PANEL_H)

    for arm in ("baseline", "minicheck", "alignscore", "factcg"):
        col = "precision_baseline" if arm == "baseline" else "precision_augmented"
        pts = [xy(b, v) for b, v in series(corpus, base, arm, col)]
        d.line(pts, fill=COLORS[arm], width=3 if arm == "baseline" else 2)
        for p in pts:
            d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=COLORS[arm])

# legend
lx, ly = X0 + 20, H - 30
for j, arm in enumerate(("baseline", "minicheck", "alignscore", "factcg")):
    xx = lx + j * 220
    d.line([xx, ly, xx + 34, ly], fill=COLORS[arm], width=3 if arm == "baseline" else 2)
    d.text((xx + 42, ly - 11), LABELS[arm], fill=(30, 30, 30), font=small)

out = ROOT / "figure_capture.png"
img.save(out)
print("wrote", out)
