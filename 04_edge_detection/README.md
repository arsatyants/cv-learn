## Module 04 — Edge Detection

An **edge** is a location in the image where pixel intensity changes sharply.
Edges usually correspond to object boundaries, surface discontinuities, or
lighting changes.

### Methods

#### Sobel (1st derivative)

Approximates the image gradient using two 3×3 kernels — one for horizontal
change (Gx), one for vertical (Gy).

```
Gx = [[-1,0,1],[-2,0,2],[-1,0,1]]   Gy = Gx^T
magnitude = sqrt(Gx² + Gy²)
direction = arctan(Gy / Gx)
```

```python
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
mag     = np.sqrt(sobel_x**2 + sobel_y**2)
```

#### Laplacian (2nd derivative)

Single operation; detects zero-crossings (where the gradient switches sign).
More sensitive to noise than Sobel — always apply a blur first.

```python
lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
```

#### Canny (recommended for most tasks)

Multi-stage pipeline:
1. Gaussian blur (built-in)
2. Sobel gradient magnitude + direction
3. Non-Maximum Suppression — thins edges to 1 pixel
4. Double threshold — classifies strong / weak / non-edges
5. Hysteresis — keeps weak edges only if connected to strong ones

```python
edges = cv2.Canny(gray, threshold1=50, threshold2=150)
```

**Rule of thumb:** `threshold2 ≈ 3 × threshold1`

### Threshold Sensitivity

| Thresholds | Result |
|------------|--------|
| Low (20/80) | More edges — catches noise |
| Medium (50/150) | Balanced |
| High (100/200) | Only dominant edges |

### Files

| File | Description |
|------|-------------|
| `edge_detection.py` | Sobel (X/Y/magnitude), Laplacian, 3 Canny thresholds, overlay |

### Running

```bash
python3 edge_detection.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/sobel_x.png` | Horizontal gradients |
| `output/sobel_y.png` | Vertical gradients |
| `output/sobel_mag.png` | Combined gradient magnitude |
| `output/laplacian.png` | Second-derivative edges |
| `output/canny_tight.png` | Canny with balanced thresholds |
| `output/canny_loose.png` | Canny — more edges |
| `output/canny_strict.png` | Canny — fewer, stronger edges |
| `output/edge_montage.png` | 2×3 comparison grid |
| `output/edges_overlay.png` | Canny edges (red) overlaid on colour image |

### References

* [Canny Edge Detection](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
* [Sobel / Laplacian](https://docs.opencv.org/4.x/d5/d0f/tutorial_py_gradients.html)
