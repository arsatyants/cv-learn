## Module 05 — Image Quantization

**Quantization** reduces the number of distinct colour values in an image.
It's fundamental to image compression, palette-based rendering (GIF, 8-bit
sprites), and understanding how JPEG/WebP lossy codecs work.

### Why Quantize?

- Compression — fewer colours → smaller file
- Segmentation aid — reduces noise, simplifies regions
- Artistic effects — posterisation, pixel-art style
- Memory budget — store a palette (256×3 bytes) + 1-byte indices

### Methods

#### 1. Uniform Quantization

Divide the 0–255 range into N equal buckets and map every pixel to the
centre of its bucket.  Fast, no training needed, but wastes levels on
colours that rarely appear.

```python
factor     = 256 // levels
quantized  = (image // factor) * factor
```

#### 2. K-Means Clustering

Group all pixel colours into k clusters; replace each pixel with its
cluster centroid.  Uses only k colours but those k colours are the ones
that best represent the actual image content.

```python
data     = image.reshape(-1, 3).astype(np.float32)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
_, labels, centers = cv2.kmeans(data, k, None, criteria, 10,
                                cv2.KMEANS_RANDOM_CENTERS)
result = np.uint8(centers)[labels.flatten()].reshape(h, w, 3)
```

### Quality Metric: PSNR

**Peak Signal-to-Noise Ratio** (dB) measures fidelity:

```
PSNR = 10 · log₁₀(MAX² / MSE)
```

| PSNR range | Perceived quality |
|------------|-------------------|
| > 40 dB | Near lossless |
| 30–40 dB | Good |
| 20–30 dB | Noticeable loss |
| < 20 dB | Heavy degradation |

### Uniform vs K-Means Trade-off

K-means k=8 produces a **better PSNR** than uniform 8-level — because it
picks the 8 most useful colours, not 8 equally spaced ones.
But k-means requires a training pass (slower) while uniform is O(1).

### Files

| File | Description |
|------|-------------|
| `quantization.py` | Uniform (5 levels) + k-means (5 k values), PSNR stats, comparison strip |

### Running

```bash
python3 quantization.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/uniform_Nlevels.png` | Uniform quantization at 2/4/8/16/32 levels |
| `output/kmeans_kN.png` | K-means palette with k=2/4/8/16/32 colours |
| `output/comparison_strip.png` | Original | Uniform 8 | K-means 8 side by side |

### References

* [cv2.kmeans](https://docs.opencv.org/4.x/d1/d5c/tutorial_py_kmeans_opencv.html)
* [K-means colour quantization](https://docs.opencv.org/4.x/d1/d5c/tutorial_py_kmeans_opencv.html)
