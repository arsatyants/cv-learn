#!/usr/bin/env python3
"""
Module 01 - Introduction to OpenCV
===================================
What OpenCV is, how to read/write/display images,
basic properties, drawing primitives.
"""
import cv2
import numpy as np
import sys, os

IMG = os.path.join(os.path.dirname(__file__), "../images/portrait.png")

# ------------------------------------------------------------------
# 1. Read an image
# ------------------------------------------------------------------
img = cv2.imread(IMG)
assert img is not None, f"Cannot load {IMG}"

print("=== Image Properties ===")
print(f"  Shape (H x W x C) : {img.shape}")
print(f"  Total pixels      : {img.shape[0] * img.shape[1]:,}")
print(f"  Data type         : {img.dtype}")
print(f"  Min / Max pixel   : {img.min()} / {img.max()}")

# ------------------------------------------------------------------
# 2. Draw on a copy
# ------------------------------------------------------------------
annotated = img.copy()
cv2.rectangle(annotated, (10, 10), (300, 50), (0, 0, 0), -1)
cv2.putText(annotated, "OpenCV Course - Module 01",
            (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
cv2.circle(annotated, (256, 200), 85, (0, 255, 0), 3)  # highlight face

# ------------------------------------------------------------------
# 3. Access individual pixels
# ------------------------------------------------------------------
b, g, r = img[100, 100]
print(f"\n=== Pixel at (100,100): B={b}  G={g}  R={r} ===")

# ------------------------------------------------------------------
# 4. Split and inspect channels
# ------------------------------------------------------------------
b_ch, g_ch, r_ch = cv2.split(img)
print(f"\n=== Channel means: B={b_ch.mean():.1f}  G={g_ch.mean():.1f}  R={r_ch.mean():.1f} ===")

# ------------------------------------------------------------------
# 5. Save outputs
# ------------------------------------------------------------------
out_dir = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(out_dir, exist_ok=True)

cv2.imwrite(os.path.join(out_dir, "annotated.png"), annotated)

# Channel visualisation (each channel as grayscale)
for name, ch in [("blue", b_ch), ("green", g_ch), ("red", r_ch)]:
    cv2.imwrite(os.path.join(out_dir, f"channel_{name}.png"), ch)

# Create a side-by-side comparison image
h, w = img.shape[:2]
side = np.zeros((h, w * 2, 3), dtype=np.uint8)
side[:, :w] = img
side[:, w:] = annotated
cv2.imwrite(os.path.join(out_dir, "comparison.png"), side)

print(f"\nOutputs saved to {out_dir}/")
print("  annotated.png       - image with drawings")
print("  channel_blue/green/red.png  - individual channels")
print("  comparison.png      - original vs annotated side-by-side")
