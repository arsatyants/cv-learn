#!/usr/bin/env python3
"""
Module 10 - Optical Flow (all types)
======================================
1. Lucas-Kanade sparse optical flow
2. Shi-Tomasi corners as tracking seeds
3. Farneback dense optical flow
4. Visualise dense flow as HSV colour wheel
5. Compare motion magnitude across frames
"""
import cv2
import numpy as np
import os, glob

FRAMES_DIR = os.path.join(os.path.dirname(__file__), "../images/video_frames")
OUT        = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

frame_paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "frame_*.png")))
frames      = [cv2.imread(p) for p in frame_paths]
grays       = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
print(f"Loaded {len(frames)} frames")

# ── 1. Lucas-Kanade Sparse Optical Flow ──────────────────────────────────────
lk_params = dict(winSize=(15,15), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 20, 0.03))
feat_params = dict(maxCorners=50, qualityLevel=0.1, minDistance=7, blockSize=7)

# Detect initial points in frame 0
p0 = cv2.goodFeaturesToTrack(grays[0], mask=None, **feat_params)
print(f"  Shi-Tomasi seed points: {len(p0)}")

colors      = np.random.randint(0, 255, (100, 3))
mask_trail  = np.zeros_like(frames[0])
prev_gray   = grays[0]
points      = p0.copy()
lk_frames   = []

for i, (frame, gray) in enumerate(zip(frames[1:], grays[1:]), 1):
    if points is None or len(points) == 0:
        break
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, **lk_params)

    if p1 is None:
        break

    good_new = p1[st==1]
    good_old = points[st==1]

    for j, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel().astype(int)
        c, d = old.ravel().astype(int)
        col  = colors[j % len(colors)].tolist()
        mask_trail = cv2.line(mask_trail, (a,b),(c,d), col, 2)
        frame      = cv2.circle(frame, (a,b), 4, col, -1)

    out = cv2.add(frame, mask_trail)
    lk_frames.append(out)

    prev_gray = gray.copy()
    points    = good_new.reshape(-1,1,2)

if lk_frames:
    cv2.imwrite(os.path.join(OUT,"lk_final_frame.png"), lk_frames[-1])
    strip_idx = [min(i,len(lk_frames)-1) for i in [0,4,9,len(lk_frames)-1]]
    cv2.imwrite(os.path.join(OUT,"lk_strip.png"),
        np.hstack([lk_frames[i] for i in strip_idx]))
    print(f"  LK strip saved ({len(lk_frames)} frames tracked)")

# ── 2. Farneback Dense Optical Flow ──────────────────────────────────────────
def flow_to_bgr(flow):
    """Convert dense flow (H×W×2) to a colour-coded BGR image."""
    h, w = flow.shape[:2]
    hsv  = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255   # full saturation
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
    hsv[..., 0] = ang * 90 / np.pi          # hue = direction (0-180)
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

fb_frames = []
magnitudes = []
prev_gray  = grays[0]

for gray in grays[1:]:
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
    magnitudes.append(mag.mean())
    fb_frames.append(flow_to_bgr(flow))
    prev_gray = gray.copy()

# Save Farneback colour-wheel legend frame
legend = np.zeros((180, 180, 3), dtype=np.uint8)
for y in range(180):
    for x in range(180):
        dy, dx = y - 90, x - 90
        angle  = np.arctan2(dy, dx)
        dist   = np.sqrt(dx**2 + dy**2)
        if dist < 90:
            legend[y,x] = [int(angle*90/np.pi)%180, int(dist/90*255), 255]
legend_bgr = cv2.cvtColor(legend, cv2.COLOR_HSV2BGR)
cv2.imwrite(os.path.join(OUT,"flow_legend.png"), legend_bgr)

# Strip of dense flow colour maps
if fb_frames:
    strip_idx = [min(i, len(fb_frames)-1) for i in [0,4,9,len(fb_frames)-1]]
    cv2.imwrite(os.path.join(OUT,"farneback_strip.png"),
        np.hstack([fb_frames[i] for i in strip_idx]))
    print(f"  Farneback strip saved  mean_mag range: {min(magnitudes):.2f}–{max(magnitudes):.2f}")

# ── 3. Overlay arrows on one frame ───────────────────────────────────────────
flow_mid = cv2.calcOpticalFlowFarneback(
    grays[9], grays[10], None, 0.5,3,15,3,5,1.2,0)

arrow_vis = frames[10].copy()
step = 16
for y in range(0, arrow_vis.shape[0], step):
    for x in range(0, arrow_vis.shape[1], step):
        fx, fy = flow_mid[y,x]
        if abs(fx)+abs(fy) > 0.5:
            ex, ey = int(x+fx*3), int(y+fy*3)
            cv2.arrowedLine(arrow_vis,(x,y),(ex,ey),(0,255,255),1,tipLength=0.4)
cv2.imwrite(os.path.join(OUT,"flow_arrows.png"), arrow_vis)
print("  Arrow flow overlay saved")

# ── 4. Motion magnitude plot ──────────────────────────────────────────────────
plot = np.ones((200, len(magnitudes)*10, 3), dtype=np.uint8)*240
max_m = max(magnitudes)
for i, m in enumerate(magnitudes):
    bar_h = int(m / max_m * 180)
    cv2.rectangle(plot,(i*10, 200-bar_h),(i*10+8,200),(100,160,255),-1)
cv2.putText(plot,f"max={max_m:.2f}",(5,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
cv2.imwrite(os.path.join(OUT,"motion_magnitude.png"), plot)
print(f"\nOutputs saved to {OUT}/")
