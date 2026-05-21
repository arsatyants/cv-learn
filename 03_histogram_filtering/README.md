## Module 03 — Image Histogram & Filtering

### What is a Histogram?

An image histogram counts how many pixels have each intensity value (0–255).
It reveals contrast, brightness distribution, and saturation at a glance.

```
Dark image  → histogram piled on the left  (low values)
Bright image → histogram piled on the right (high values)
Good contrast → histogram spread across the full range
```

### Histogram Equalisation

Redistributes intensities so the histogram becomes roughly flat → more
contrast without knowing anything about the scene.

| Method | Function | Notes |
|--------|----------|-------|
| Global equalisation | `cv2.equalizeHist` | Simple, can over-enhance |
| CLAHE | `cv2.createCLAHE` | Local contrast, clip limit avoids noise amplification |

### Spatial Filters (Convolution)

Every filter slides a **kernel** over the image and replaces each pixel with
a weighted sum of its neighbourhood.

| Filter | OpenCV call | Effect |
|--------|-------------|--------|
| Box blur | `cv2.blur(img, (k,k))` | Simple average — fast, blurs edges |
| Gaussian blur | `cv2.GaussianBlur(img,(k,k),σ)` | Smooth bell-curve weights — natural blur |
| Median blur | `cv2.medianBlur(img, k)` | Replaces with neighbourhood median — best for salt & pepper noise |
| Bilateral | `cv2.bilateralFilter(img, d, σc, σs)` | Blurs flat areas, preserves edges |

### Morphological Operations

Work on binary (thresholded) images; use a structuring element (kernel).

| Operation | Effect |
|-----------|--------|
| Erode | Shrinks white regions — removes thin protrusions |
| Dilate | Expands white regions — fills small holes |
| Open (erode → dilate) | Removes small white noise |
| Close (dilate → erode) | Fills small black holes inside objects |
| Gradient (dilate − erode) | Extracts object outlines |

### Files

| File | Description |
|------|-------------|
| `histogram_filtering.py` | Histograms, equalisation, 4 spatial filters, morphology strip |

### Running

```bash
python3 histogram_filtering.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/histogram_bgr.png` | B/G/R histograms stacked vertically |
| `output/gray_original.png` | Source grayscale |
| `output/equalised.png` | Global histogram equalisation |
| `output/clahe.png` | CLAHE local equalisation |
| `output/filter_box.png` | Box blur |
| `output/filter_gaussian.png` | Gaussian blur |
| `output/filter_median.png` | Median filter (noise removed) |
| `output/filter_bilateral.png` | Bilateral (edges preserved) |
| `output/morphology_strip.png` | binary → erode → dilate → open → close |

### References

* [Histograms in OpenCV](https://docs.opencv.org/4.x/de/db2/tutorial_py_table_of_contents_histograms.html)
* [Image Filtering](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html)
* [Morphological Ops](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)
