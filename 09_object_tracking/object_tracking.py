#!/usr/bin/env python3
"""
Module 09 - Object Tracking on Video
======================================
Background subtraction: MOG2, KNN.
Contour-based tracking with trajectory.
Mean-Shift and CAMShift.
All OpenCV tracker types compared: MIL, KCF, CSRT.
"""
import cv2
import numpy as np
import os, glob

FRAMES_DIR = os.path.join(os.path.dirname(__file__), "../images/video_frames")
OUT        = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

frame_paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "frame_*.png")))
frames      = [cv2.imread(p) for p in frame_paths]
print(f"Loaded {len(frames)} frames  {frames[0].shape}")

# ── 1. Background Subtraction ────────────────────────────────────────────────
mog2    = cv2.createBackgroundSubtractorMOG2(history=10, varThreshold=50)
knn_sub = cv2.createBackgroundSubtractorKNN(history=10, dist2Threshold=400)

mog_masks, knn_masks = [], []
for f in frames:
    mog_masks.append(mog2.apply(f))
    knn_masks.append(knn_sub.apply(f))

for i in [5, 10, 15]:
    strip = np.hstack([frames[i],
                       cv2.cvtColor(mog_masks[i], cv2.COLOR_GRAY2BGR),
                       cv2.cvtColor(knn_masks[i], cv2.COLOR_GRAY2BGR)])
    cv2.imwrite(os.path.join(OUT, f"bg_sub_frame{i:02d}.png"), strip)
print(f"MOG2 fg pixels range: {min(m.sum()//255 for m in mog_masks)}–{max(m.sum()//255 for m in mog_masks)}")

# ── 2. Contour Tracking ───────────────────────────────────────────────────────
kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
trajectory = []
tracked_frames = []

for frame, mask in zip(frames, mog_masks):
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vis = frame.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) < 200:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        cx, cy = x+w//2, y+h//2
        trajectory.append((cx, cy))
        cv2.rectangle(vis,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.circle(vis,(cx,cy),4,(0,0,255),-1)
    for j in range(1,len(trajectory)):
        cv2.line(vis, trajectory[j-1], trajectory[j],(255,0,0),1)
    tracked_frames.append(vis)

cv2.imwrite(os.path.join(OUT,"tracking_final_frame.png"), tracked_frames[-1])
cv2.imwrite(os.path.join(OUT,"tracking_strip.png"),
    np.hstack([tracked_frames[4],tracked_frames[9],tracked_frames[14],tracked_frames[-1]]))
print(f"Contour tracker: {len(trajectory)} trajectory points")

# ── 3. Mean-Shift & CAMShift ─────────────────────────────────────────────────
hsv0     = cv2.cvtColor(frames[0], cv2.COLOR_BGR2HSV)
roi_x,roi_y,roi_w,roi_h = 40,100,40,40
roi_hist = cv2.calcHist([hsv0[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]],[0],None,[180],[0,180])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)
track_window = (roi_x, roi_y, roi_w, roi_h)
criteria = (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 1)

ms_frames, cam_frames = [], []
for frame in frames:
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    back = cv2.calcBackProject([hsv],[0],roi_hist,[0,180],1)

    _, tw  = cv2.meanShift(back, track_window, criteria)
    x,y,w,h = tw
    v1 = frame.copy(); cv2.rectangle(v1,(x,y),(x+w,y+h),(255,0,0),2)
    cv2.putText(v1,"MeanShift",(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,0,0),1)
    ms_frames.append(v1)

    ret, _ = cv2.CamShift(back, track_window, criteria)
    pts = np.intp(cv2.boxPoints(ret))
    v2 = frame.copy(); cv2.polylines(v2,[pts],True,(0,255,0),2)
    cv2.putText(v2,"CAMShift",(pts[:,0].min(),pts[:,1].min()-4),
                cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,0),1)
    cam_frames.append(v2)

cv2.imwrite(os.path.join(OUT,"meanshift_strip.png"),
    np.hstack([ms_frames[0],ms_frames[9],ms_frames[-1]]))
cv2.imwrite(os.path.join(OUT,"camshift_strip.png"),
    np.hstack([cam_frames[0],cam_frames[9],cam_frames[-1]]))
print("MeanShift + CAMShift strips saved")

# ── 4. All OpenCV Trackers compared ──────────────────────────────────────────
TRACKER_DEFS = [
    ("MIL",  cv2.TrackerMIL_create,  (0,255,100)),
    ("KCF",  cv2.TrackerKCF_create,  (0,180,255)),
    ("CSRT", cv2.TrackerCSRT_create, (255,80,80)),
]

init_box = (40, 100, 40, 40)   # x, y, w, h  around the moving circle

# Run all trackers, collect last 3 keyframes each
tracker_results = {}  # name → list of annotated frames
for tname, tfn, tcolor in TRACKER_DEFS:
    tracker = tfn()
    tracker.init(frames[0], init_box)
    t_frames = []
    lost_at  = None
    for fi, frame in enumerate(frames):
        ok, box = tracker.update(frame)
        vis = frame.copy()
        if ok:
            x,y,w,h = [int(v) for v in box]
            cv2.rectangle(vis,(x,y),(x+w,y+h),tcolor,2)
            cv2.putText(vis, tname, (x, max(y-4,10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, tcolor, 1)
        else:
            if lost_at is None: lost_at = fi
            cv2.putText(vis,"Lost",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,200),2)
        t_frames.append(vis)
    tracker_results[tname] = t_frames
    status = f"lost at frame {lost_at}" if lost_at else "tracked all 20 frames"
    print(f"  {tname:6s}: {status}")

# ── Comparison grid: rows=tracker, cols=frame 0 / 9 / 19 ──────────────────
key_frames = [0, 9, 19]
rows = []
for tname, _, tcolor in TRACKER_DEFS:
    row_imgs = []
    for fi in key_frames:
        cell = tracker_results[tname][fi].copy()
        # label: frame index
        cv2.putText(cell, f"f{fi}", (2, cell.shape[0]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)
        row_imgs.append(cell)
    rows.append(np.hstack(row_imgs))

# Add header row
cell_h, cell_w = rows[0].shape[0], rows[0].shape[1]//3
header = np.zeros((28, cell_w*3, 3), dtype=np.uint8)
for i, fi in enumerate(key_frames):
    cv2.putText(header, f"Frame {fi}", (i*cell_w+8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)

comparison_grid = np.vstack([header] + rows)

# Add tracker-name sidebar labels
label_bar = np.zeros((comparison_grid.shape[0], 60, 3), dtype=np.uint8)
bar_h = rows[0].shape[0]
for i, (tname, _, tcolor) in enumerate(TRACKER_DEFS):
    y_mid = 28 + i*bar_h + bar_h//2
    cv2.putText(label_bar, tname, (2, y_mid),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, tcolor, 1)

comparison_grid = np.hstack([label_bar, comparison_grid])
cv2.imwrite(os.path.join(OUT, "trackers_comparison.png"), comparison_grid)
print("Tracker comparison grid saved")

# Save individual strips too
for tname, _, _ in TRACKER_DEFS:
    strip = np.hstack([tracker_results[tname][fi] for fi in key_frames])
    cv2.imwrite(os.path.join(OUT, f"tracker_{tname.lower()}_strip.png"), strip)

print(f"\nOutputs saved to {OUT}/")
