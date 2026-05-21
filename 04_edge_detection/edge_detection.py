#!/usr/bin/env python3
"""
Module 04 - Edge Detection
===========================
Sobel, Laplacian, Canny, and a manual gradient comparison.
"""
import cv2
import numpy as np
import os

IMG = os.path.join(os.path.dirname(__file__), "../images/shapes.png")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

img  = cv2.imread(IMG)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

cv2.imwrite(os.path.join(OUT, "source_gray.png"), gray)

# ------------------------------------------------------------------
# 1. Sobel — gradient in X and Y separately
# ------------------------------------------------------------------
sobel_x  = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
sobel_y  = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
sobel_mag = np.clip(sobel_mag, 0, 255).astype(np.uint8)
sobel_dir = np.arctan2(np.abs(sobel_y), np.abs(sobel_x))
sobel_dir_deg = np.degrees(sobel_dir)

cv2.imwrite(os.path.join(OUT, "sobel_x.png"),  np.abs(sobel_x).clip(0,255).astype(np.uint8))
cv2.imwrite(os.path.join(OUT, "sobel_y.png"),  np.abs(sobel_y).clip(0,255).astype(np.uint8))
cv2.imwrite(os.path.join(OUT, "sobel_mag.png"), sobel_mag)
print(f"Sobel  — max gradient magnitude: {sobel_mag.max()}, mean angle: {sobel_dir_deg.mean():.1f}°")

# ------------------------------------------------------------------
# 2. Laplacian — second derivative (detects zero-crossings)
# ------------------------------------------------------------------
laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3)
laplacian_abs = np.abs(laplacian).clip(0, 255).astype(np.uint8)
cv2.imwrite(os.path.join(OUT, "laplacian.png"), laplacian_abs)
print(f"Laplacian — max: {laplacian_abs.max()}")

# ------------------------------------------------------------------
# 3. Canny — the gold standard for edges
#    Uses: Gaussian → Sobel → NMS → double threshold → hysteresis
# ------------------------------------------------------------------
canny_tight  = cv2.Canny(blurred, 50,  150)   # more selective
canny_loose  = cv2.Canny(blurred, 20,  80)    # catches more edges
canny_strict = cv2.Canny(blurred, 100, 200)   # only strong edges

cv2.imwrite(os.path.join(OUT, "canny_tight.png"),  canny_tight)
cv2.imwrite(os.path.join(OUT, "canny_loose.png"),  canny_loose)
cv2.imwrite(os.path.join(OUT, "canny_strict.png"), canny_strict)
for name, c in [("tight(50,150)", canny_tight),
                ("loose(20,80)",  canny_loose),
                ("strict(100,200)",canny_strict)]:
    pct = c.sum() // 255 / c.size * 100
    print(f"  Canny {name}: {c.sum()//255:5,} edge pixels  ({pct:.2f}% of image)")

# ------------------------------------------------------------------
# 4. Comparison montage
# ------------------------------------------------------------------
row1 = np.hstack([gray, blurred, sobel_mag])
row2 = np.hstack([laplacian_abs, canny_loose, canny_tight])
montage = np.vstack([row1, row2])
cv2.imwrite(os.path.join(OUT, "edge_montage.png"), montage)

# ------------------------------------------------------------------
# 5. Overlay edges on original (coloured)
# ------------------------------------------------------------------
overlay = img.copy()
overlay[canny_tight > 0] = [0, 0, 255]
cv2.imwrite(os.path.join(OUT, "edges_overlay.png"), overlay)

print(f"\nOutputs saved to {OUT}/")
