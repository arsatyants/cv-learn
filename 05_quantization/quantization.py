#!/usr/bin/env python3
"""
Module 05 - Image Quantization
================================
Reduce the number of distinct colours in an image using:
  - Uniform quantization (simple bit-masking)
  - k-means clustering (optimal palette)
Compare file sizes and visual quality.
"""
import cv2
import numpy as np
import os

IMG = os.path.join(os.path.dirname(__file__), "../images/portrait.png")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

img = cv2.imread(IMG)

# ------------------------------------------------------------------
# 1. Uniform quantization — round each channel to N levels
# ------------------------------------------------------------------
def uniform_quantize(image, levels):
    """Reduce each channel to `levels` distinct values."""
    factor = 256 // levels
    quantized = (image // factor) * factor
    return quantized.astype(np.uint8)

results_uniform = {}
for levels in [2, 4, 8, 16, 32]:
    q = uniform_quantize(img, levels)
    path = os.path.join(OUT, f"uniform_{levels}levels.png")
    cv2.imwrite(path, q)
    unique = len(np.unique(q.reshape(-1, 3), axis=0))
    mse = np.mean((img.astype(float) - q.astype(float))**2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    results_uniform[levels] = (unique, mse, psnr)
    print(f"  Uniform {levels:2d} levels: {unique:5d} unique colours | MSE={mse:7.2f} | PSNR={psnr:.1f} dB")

# ------------------------------------------------------------------
# 2. K-means colour quantization (optimal palette)
# ------------------------------------------------------------------
def kmeans_quantize(image, k):
    h, w = image.shape[:2]
    data = image.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()].reshape(h, w, 3)
    return quantized

print()
for k in [2, 4, 8, 16, 32]:
    q = kmeans_quantize(img, k)
    path = os.path.join(OUT, f"kmeans_k{k}.png")
    cv2.imwrite(path, q)
    mse  = np.mean((img.astype(float) - q.astype(float))**2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    print(f"  K-means k={k:2d}: {k:5d} unique colours | MSE={mse:7.2f} | PSNR={psnr:.1f} dB")

# ------------------------------------------------------------------
# 3. Comparison strip: original vs uniform vs k-means
# ------------------------------------------------------------------
orig_small = cv2.resize(img, (256, 256))
unif_small = cv2.resize(uniform_quantize(img, 8),  (256, 256))
kme_small  = cv2.resize(kmeans_quantize(img, 8),   (256, 256))

# Add label banners
def add_label(image, text):
    out = image.copy()
    cv2.rectangle(out, (0, 0), (256, 28), (0, 0, 0), -1)
    cv2.putText(out, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    return out

strip = np.hstack([
    add_label(orig_small, "Original"),
    add_label(unif_small, "Uniform 8 levels"),
    add_label(kme_small,  "K-means k=8"),
])
cv2.imwrite(os.path.join(OUT, "comparison_strip.png"), strip)
print(f"\nComparison strip saved. Outputs in {OUT}/")
