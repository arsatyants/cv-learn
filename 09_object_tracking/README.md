## Module 09 — Object Tracking on Video

Tracking means following an object across consecutive frames.
Two broad strategies:
1. **Detect in every frame** (background subtraction + contours)
2. **Initialize once, track forward** (discriminative trackers)

### Background Subtraction

Models the background; anything that deviates is foreground.

| Algorithm | Notes |
|-----------|-------|
| **MOG2** | Mixture of Gaussians; handles slow lighting changes |
| **KNN** | K-Nearest Neighbours; better for complex backgrounds |

```python
sub   = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=50)
mask  = sub.apply(frame)   # binary foreground mask
```

After subtraction: morphological open/close to remove noise, then find contours.

### Mean-Shift & CAMShift

Both are density-based trackers using a colour histogram backprojection map.

- **Mean-Shift** — window slides to the highest density peak, fixed size
- **CAMShift** — extends Mean-Shift by also updating window size/rotation

```python
roi_hist = cv2.calcHist([roi_hsv], [0], None, [180], [0,180])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

back = cv2.calcBackProject([hsv], [0], roi_hist, [0,180], 1)
_, window  = cv2.meanShift(back, track_window, criteria)
ret, window = cv2.CamShift(back, track_window, criteria)
```

### Modern Discriminative Trackers

| Tracker | Speed | Accuracy | Notes |
|---------|-------|----------|-------|
| **MIL** | Medium | Good | Online Multiple Instance Learning |
| **KCF** | Fast | Good | Kernelised Correlation Filter (contrib) |
| **CSRT** | Slow | Best | Channel + Spatial Reliability (contrib) |

```python
tracker = cv2.TrackerMIL_create()
tracker.init(frame, (x, y, w, h))   # initialise with bounding box

ok, box = tracker.update(next_frame)
if ok:
    x, y, w, h = [int(v) for v in box]
```

### Files

| File | Description |
|------|-------------|
| `object_tracking.py` | MOG2/KNN bg sub, contour tracker, MeanShift, CAMShift, MIL |

### Running

```bash
python3 object_tracking.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/bg_sub_frame*.png` | Frame | MOG2 mask | KNN mask |
| `output/tracking_strip.png` | Contour tracking at frames 4,9,14,19 |
| `output/tracking_final_frame.png` | Last frame with full trajectory path |
| `output/meanshift_strip.png` | Mean-Shift at 3 time points |
| `output/camshift_strip.png` | CAMShift (adaptive bounding rotated box) |
| `output/tracker_mil_strip.png` | MIL tracker at 3 time points |

### References

* [Background Subtraction](https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html)
* [MeanShift & CamShift](https://docs.opencv.org/4.x/db/df8/tutorial_py_meanshift.html)
* [Object Tracking API](https://docs.opencv.org/4.x/d9/df8/classcv_1_1Tracker.html)
