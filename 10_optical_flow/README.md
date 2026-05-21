## Module 10 — Optical Flow (All Types)

**Optical flow** estimates the apparent motion of pixels between consecutive
frames.  It answers: *"where did this pixel go?"*

### Types

#### Sparse Optical Flow — Lucas-Kanade

Tracks a small set of selected feature points (corners).
Uses a local window assumption: all pixels in a small region move similarly.

```python
p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=50, qualityLevel=0.1,
                              minDistance=7, blockSize=7)

lk_params = dict(winSize=(15,15), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 20, 0.03))

p1, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk_params)
good_new = p1[status==1]
good_old = p0[status==1]
```

`maxLevel=3` means a 3-level image pyramid — handles large motions.

#### Dense Optical Flow — Farneback

Computes a flow vector **(dx, dy)** for **every pixel** using polynomial
expansion to approximate the neighbourhood.

```python
flow = cv2.calcOpticalFlowFarneback(
    prev_gray, gray, None,
    pyr_scale=0.5,   # scale between pyramid levels
    levels=3,        # pyramid depth
    winsize=15,      # averaging window
    iterations=3,
    poly_n=5,        # neighbourhood size for polynomial
    poly_sigma=1.2,  # Gaussian smoothing
    flags=0
)
# flow.shape == (H, W, 2)   flow[...,0]=dx   flow[...,1]=dy
```

**Visualise as colour:**  direction → hue, magnitude → value.

```python
mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1])
hsv[...,0] = ang * 90 / np.pi    # hue encodes direction
hsv[...,2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
```

### Comparison

| Method | Cost | Output | Use case |
|--------|------|--------|----------|
| Lucas-Kanade | Low | Sparse vectors | Feature tracking, SLAM |
| Farneback | High | Dense field | Action recognition, video stabilisation |
| DISFlow (cv2.DISOpticalFlow) | Medium | Dense field | Real-time dense (contrib) |
| DeepFlow / FlowNet | GPU | Dense field | Accurate scene understanding |

### Files

| File | Description |
|------|-------------|
| `optical_flow.py` | LK sparse, Farneback dense, colour-coded visualisation, arrow overlay |

### Running

```bash
python3 optical_flow.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/lk_strip.png` | Sparse LK tracks with colour trails at 4 time points |
| `output/lk_final_frame.png` | Full trail at last frame |
| `output/farneback_strip.png` | Dense flow colour maps at 4 time points |
| `output/flow_legend.png` | HSV colour wheel — direction → hue, magnitude → brightness |
| `output/flow_arrows.png` | Dense flow shown as arrows on frame |
| `output/motion_magnitude.png` | Mean flow magnitude bar chart per frame |

### References

* [Optical Flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
* [Farneback 2003 paper](https://link.springer.com/chapter/10.1007/3-540-45103-X_50)
