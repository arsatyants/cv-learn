## Module 06 — Image Features & SIFT

A **feature** is a compact, distinctive description of a local image region.
Good features are repeatable across changes in scale, rotation, and lighting.

### Feature Detectors

| Detector | Speed | Invariance | Use case |
|----------|-------|-----------|----------|
| **Harris** | Fast | Rotation | Corner detection, classic |
| **FAST** | Very fast | — | Real-time on mobile/embedded |
| **ORB** | Fast | Scale + rotation | Patent-free SIFT alternative |
| **SIFT** | Moderate | Scale + rotation + illumination | Highest quality matching |

### Harris Corners

Looks for locations where intensity changes in all directions.
Response R = det(M) − k·trace(M)²; corner where R is large and positive.

```python
harris = cv2.cornerHarris(gray.astype(np.float32), blockSize=2, ksize=3, k=0.04)
img[harris > 0.01 * harris.max()] = [0, 0, 255]
```

### SIFT — Scale Invariant Feature Transform

1. Build a **DoG scale space** — detect blobs at multiple scales
2. Refine keypoint location to sub-pixel accuracy
3. Compute dominant **orientation** from gradient histogram
4. Build a **128-dim descriptor** from 4×4 gradient histograms

```python
sift = cv2.SIFT_create(nfeatures=500)
keypoints, descriptors = sift.detectAndCompute(gray, None)
```

Each descriptor is a 128-float vector. Similar patches produce similar vectors
even after scale/rotation change → enables robust cross-image matching.

### Feature Matching with Lowe's Ratio Test

```python
bf  = cv2.BFMatcher(cv2.NORM_L2)
raw = bf.knnMatch(desc1, desc2, k=2)
# Keep match only if it's significantly better than the second-best
good = [m for m, n in raw if m.distance < 0.75 * n.distance]
```

### Homography from Matched Features

Once you have 4+ matched point pairs, `findHomography` + RANSAC gives you
the projective transformation between the two views.

```python
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
```

### Files

| File | Description |
|------|-------------|
| `features_sift.py` | Harris, FAST, ORB, SIFT detection + matching + homography |

### Running

```bash
python3 features_sift.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/harris_corners.png` | Red pixels at Harris corners |
| `output/fast_keypoints.png` | FAST keypoints drawn |
| `output/orb_keypoints.png` | ORB rich keypoints (scale circles + orientation) |
| `output/sift_keypoints.png` | SIFT rich keypoints |
| `output/sift_matches.png` | 40 best SIFT matches between original and rotated view |
| `output/homography_result.png` | RANSAC homography bounding box on second view |

### References

* [SIFT tutorial](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html)
* [Feature Matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)
* [Homography](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)
