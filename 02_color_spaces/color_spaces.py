#!/usr/bin/env python3
"""
Module 02 - Color Spaces
=========================
Convert between BGR, RGB, Grayscale, HSV, LAB, YCrCb.
Show how HSV makes colour-based masking trivial.
"""
import cv2
import numpy as np
import os

IMG  = os.path.join(os.path.dirname(__file__), "../images/portrait.png")
IMG2 = os.path.join(os.path.dirname(__file__), "../images/colorblocks.png")
OUT  = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

img    = cv2.imread(IMG)
blocks = cv2.imread(IMG2)

# ------------------------------------------------------------------
# Conversions
# ------------------------------------------------------------------
conversions = {
    "gray"   : cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
    "rgb"    : cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
    "hsv"    : cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
    "lab"    : cv2.cvtColor(img, cv2.COLOR_BGR2LAB),
    "ycrcb"  : cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb),
}

for name, converted in conversions.items():
    out_path = os.path.join(OUT, f"{name}.png")
    cv2.imwrite(out_path, converted)
    ch = 1 if len(converted.shape) == 2 else converted.shape[2]
    print(f"  {name:10s}: shape={converted.shape}  dtype={converted.dtype}  channels={ch}")

# ------------------------------------------------------------------
# HSV colour range masking (isolate "skin"-ish range)
# ------------------------------------------------------------------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lower_skin = np.array([0,  20,  70], dtype=np.uint8)
upper_skin = np.array([25, 255, 255], dtype=np.uint8)
mask  = cv2.inRange(hsv, lower_skin, upper_skin)
masked = cv2.bitwise_and(img, img, mask=mask)
cv2.imwrite(os.path.join(OUT, "skin_mask.png"),   mask)
cv2.imwrite(os.path.join(OUT, "skin_masked.png"), masked)
print(f"\n  skin mask: {mask.sum()//255:,} pixels matched")

# ------------------------------------------------------------------
# HSV masking on colour blocks - isolate green
# ------------------------------------------------------------------
hsv_blocks = cv2.cvtColor(blocks, cv2.COLOR_BGR2HSV)
lower_green = np.array([40, 50, 50],  dtype=np.uint8)
upper_green = np.array([80, 255, 255], dtype=np.uint8)
green_mask   = cv2.inRange(hsv_blocks, lower_green, upper_green)
green_result = cv2.bitwise_and(blocks, blocks, mask=green_mask)
cv2.imwrite(os.path.join(OUT, "green_mask.png"),   green_mask)
cv2.imwrite(os.path.join(OUT, "green_masked.png"), green_result)
print(f"  green mask: {green_mask.sum()//255:,} pixels matched (expected 30000)")

# ------------------------------------------------------------------
# Channel split montage for HSV
# ------------------------------------------------------------------
h_ch, s_ch, v_ch = cv2.split(hsv)
combined = np.hstack([h_ch, s_ch, v_ch])
cv2.imwrite(os.path.join(OUT, "hsv_channels.png"), combined)

print(f"\nOutputs saved to {OUT}/")
