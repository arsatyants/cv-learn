#!/usr/bin/env python3
"""
Module 03 - Image Histogram & Filtering
=========================================
Compute and equalise histograms.
Apply box, Gaussian, median, bilateral filters.
Morphological operations: erosion, dilation, open/close.
"""
import cv2
import numpy as np
import os

IMG  = os.path.join(os.path.dirname(__file__), "../images/gradient_noisy.png")
IMG2 = os.path.join(os.path.dirname(__file__), "../images/shapes.png")
OUT  = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

img   = cv2.imread(IMG)
gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ------------------------------------------------------------------
# 1. Histogram calculation
# ------------------------------------------------------------------
hist_b = cv2.calcHist([img], [0], None, [256], [0, 256])
hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
hist_r = cv2.calcHist([img], [2], None, [256], [0, 256])

print("=== Histogram Stats (grayscale) ===")
print(f"  Mean pixel value  : {gray.mean():.1f}")
print(f"  Std dev           : {gray.std():.1f}")
print(f"  Most common bin   : {hist_b.argmax()}")

# Render histogram as a small PNG without matplotlib
def draw_hist(hist, color, height=200):
    w = 256
    canvas = np.ones((height, w, 3), dtype=np.uint8) * 255
    norm = hist / hist.max() * (height - 10)
    for i, v in enumerate(norm.ravel()):
        cv2.line(canvas, (i, height), (i, height - int(v)), color, 1)
    return canvas

hist_img = np.vstack([
    draw_hist(hist_b, (200, 0, 0)),
    draw_hist(hist_g, (0, 200, 0)),
    draw_hist(hist_r, (0, 0, 200)),
])
cv2.imwrite(os.path.join(OUT, "histogram_bgr.png"), hist_img)

# ------------------------------------------------------------------
# 2. Histogram equalisation
# ------------------------------------------------------------------
equ   = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_img = clahe.apply(gray)

cv2.imwrite(os.path.join(OUT, "gray_original.png"),  gray)
cv2.imwrite(os.path.join(OUT, "equalised.png"),       equ)
cv2.imwrite(os.path.join(OUT, "clahe.png"),            clahe_img)
print(f"\n  Original std: {gray.std():.1f}  →  Equalised std: {equ.std():.1f}")

# ------------------------------------------------------------------
# 3. Spatial filters
# ------------------------------------------------------------------
noisy_img  = cv2.imread(IMG)   # already noisy

box     = cv2.blur(noisy_img, (5, 5))
gauss   = cv2.GaussianBlur(noisy_img, (5, 5), 0)
median  = cv2.medianBlur(noisy_img, 5)
bilat   = cv2.bilateralFilter(noisy_img, 9, 75, 75)

for name, result in [("box", box), ("gaussian", gauss),
                     ("median", median), ("bilateral", bilat)]:
    cv2.imwrite(os.path.join(OUT, f"filter_{name}.png"), result)
    diff = np.abs(noisy_img.astype(int) - result.astype(int)).mean()
    print(f"  {name:12s} filter: mean diff from original = {diff:.2f}")

# ------------------------------------------------------------------
# 4. Morphological operations
# ------------------------------------------------------------------
shapes = cv2.imread(IMG2, cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(shapes, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((7, 7), np.uint8)

eroded  = cv2.erode(binary, kernel, iterations=1)
dilated = cv2.dilate(binary, kernel, iterations=1)
opened  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
closed  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)

morph_strip = np.hstack([binary, eroded, dilated, opened, closed])
cv2.imwrite(os.path.join(OUT, "morphology_strip.png"), morph_strip)
cv2.imwrite(os.path.join(OUT, "morph_gradient.png"),   gradient)
print(f"\n  Morphology strip saved (binary | erode | dilate | open | close)")

print(f"\nOutputs saved to {OUT}/")
