#!/usr/bin/env python3
"""Generate all test images used by the course modules."""
import cv2
import numpy as np
import os

OUT = os.path.dirname(__file__)

def save(name, img):
    path = os.path.join(OUT, name)
    cv2.imwrite(path, img)
    print(f"  saved {path}")

# --- lena-like synthetic face-ish portrait (gradient + circles) ---
img = np.zeros((512, 512, 3), dtype=np.uint8)
for y in range(512):
    for x in range(512):
        img[y, x] = [int(x*0.5), int(y*0.4), 200 - int((x+y)*0.2) % 200]
cv2.circle(img, (256, 200), 80, (200, 170, 140), -1)   # head
cv2.circle(img, (220, 190), 12, (60, 40, 30), -1)       # left eye
cv2.circle(img, (292, 190), 12, (60, 40, 30), -1)       # right eye
cv2.ellipse(img, (256, 240), (30, 15), 0, 0, 180, (120, 60, 60), 3)  # mouth
cv2.rectangle(img, (176, 270), (336, 400), (180, 140, 110), -1)  # body
img = cv2.GaussianBlur(img, (7, 7), 2)
save("portrait.png", img)

# --- simple geometric shapes (good for edges) ---
shapes = np.ones((400, 600, 3), dtype=np.uint8) * 240
cv2.rectangle(shapes, (50, 50), (200, 200), (30, 80, 200), -1)
cv2.circle(shapes, (350, 125), 80, (20, 180, 50), -1)
cv2.ellipse(shapes, (520, 200), (60, 90), 30, 0, 360, (200, 50, 50), -1)
pts = np.array([[100,300],[200,220],[300,300],[250,370],[150,370]], np.int32)
cv2.fillPoly(shapes, [pts], (180, 120, 20))
shapes = cv2.GaussianBlur(shapes, (3, 3), 0)
save("shapes.png", shapes)

# --- noisy gradient (good for histogram / filtering) ---
grad = np.zeros((400, 600, 3), dtype=np.uint8)
for x in range(600):
    val = int(x / 600 * 255)
    grad[:, x] = [val, val//2, 255 - val]
noise = np.random.randint(0, 50, grad.shape, dtype=np.uint8)
grad = cv2.add(grad, noise)
save("gradient_noisy.png", grad)

# --- checkerboard (affine transform test) ---
board = np.zeros((400, 400, 3), dtype=np.uint8)
sq = 40
for r in range(0, 400, sq):
    for c in range(0, 400, sq):
        if (r // sq + c // sq) % 2 == 0:
            board[r:r+sq, c:c+sq] = 255
save("checkerboard.png", board)

# --- multi-color blocks (quantization / color space) ---
blocks = np.zeros((300, 600, 3), dtype=np.uint8)
colors = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(0,255,255),(255,0,255)]
for i, c in enumerate(colors):
    blocks[:, i*100:(i+1)*100] = c
save("colorblocks.png", blocks)

# --- fake "video frame" sequence for optical flow ---
os.makedirs(os.path.join(OUT, "video_frames"), exist_ok=True)
for i in range(20):
    frame = np.ones((240, 320, 3), dtype=np.uint8) * 50
    cx = 60 + i * 10
    cy = 120 + int(20 * np.sin(i * 0.5))
    cv2.circle(frame, (cx, cy), 20, (0, 200, 255), -1)
    cv2.rectangle(frame, (200, 80), (280, 160), (100, 255, 100), -1)
    fpath = os.path.join(OUT, "video_frames", f"frame_{i:03d}.png")
    cv2.imwrite(fpath, frame)
print(f"  saved 20 video frames")

print("All test images generated.")
