## Module 07 — Affine & Perspective Transforms

**Geometric transforms** map every pixel from a source image to a new
position in the destination image.

### Affine Transform

Preserves parallelism — parallel lines stay parallel after the transform.
Represented by a 2×3 matrix applied via `cv2.warpAffine`.

| Transform | Matrix | Notes |
|-----------|--------|-------|
| Translation | `[[1,0,tx],[0,1,ty]]` | Shift by (tx, ty) |
| Rotation | `cv2.getRotationMatrix2D(center, angle, scale)` | Clockwise positive |
| Scale | `[[sx,0,0],[0,sy,0]]` | Or just `cv2.resize` |
| Shear | `[[1,sh,0],[0,1,0]]` | Horizontal lean |
| 3-point affine | `cv2.getAffineTransform(src3, dst3)` | Fully general affine |

```python
M   = cv2.getRotationMatrix2D(center=(w//2,h//2), angle=30, scale=1.0)
out = cv2.warpAffine(img, M, (w, h))
```

### Perspective Transform (Homography)

More general — maps any quadrilateral to any other quadrilateral.
Does NOT preserve parallelism.  Needs 4 point pairs.  Uses a 3×3 matrix.

```python
M   = cv2.getPerspectiveTransform(src_quad, dst_quad)   # 4×2 float32 arrays
out = cv2.warpPerspective(img, M, (out_w, out_h))
```

**Classic use: document scanner** — detect page corners, warp to rectangle.

### Interpolation Modes

| Flag | Speed | Quality |
|------|-------|---------|
| `INTER_NEAREST` | Fastest | Pixelated |
| `INTER_LINEAR` | Fast | Good (default) |
| `INTER_CUBIC` | Slow | Better |
| `INTER_LANCZOS4` | Slowest | Best for downscale |
| `INTER_AREA` | — | Best for downscale |

### Files

| File | Description |
|------|-------------|
| `affine_transform.py` | Translation, rotation, scale, shear, 3-point affine, perspective, document de-warp |

### Running

```bash
python3 affine_transform.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/1_translation.png` | Shifted checkerboard |
| `output/2_rotation.png` | 30° rotation |
| `output/3_scaling.png` | 1.5× scale |
| `output/4_shear.png` | Horizontal shear |
| `output/5_affine_3pt.png` | Affine from 3 point correspondences |
| `output/6_perspective.png` | Perspective warp of central square |
| `output/7_doc_dewarp.png` | Simulated document de-warp |
| `output/montage.png` | 4×2 grid of all transforms |

### References

* [Geometric Transforms](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html)
* [Homography explained](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)
