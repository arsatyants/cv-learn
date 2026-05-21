## Module 01 — Introduction to OpenCV

OpenCV (Open Source Computer Vision Library) is an open-source library
with 2500+ optimised algorithms for real-time image and video processing.
Written in C++, it ships first-class Python bindings used everywhere
from academic research to production robotics and autonomous vehicles.

### What OpenCV Can Do

| Domain | Examples |
|--------|----------|
| Image I/O | read/write/display JPEG, PNG, TIFF, WebP, raw formats |
| Image processing | filtering, morphology, transforms, histograms |
| Feature detection | SIFT, ORB, FAST, Harris corners |
| Object detection | Haar cascades, HOG, DNN module (YOLO, MobileNet …) |
| Video analysis | optical flow, background subtraction, tracking |
| 3D / stereo | depth estimation, calibration, pose estimation |
| ML integration | k-NN, SVM, random forests (cv2.ml) + DNN module |

### Key Concepts

- **BGR** — OpenCV stores colour as Blue-Green-Red (not RGB)
- **numpy array** — every image is just an `ndarray` (H × W × C, uint8)
- **ROI** — Region of Interest, a simple array slice
- **in-place vs copy** — many functions return new arrays; prefer `.copy()`

### Files

| File | Description |
|------|-------------|
| `intro.py` | Read image, inspect properties, draw primitives, split channels |

### Running

```bash
python3 intro.py
# outputs saved to output/
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/annotated.png` | Original portrait with rectangle, text and circle overlaid |
| `output/channel_blue.png` | Blue channel (grayscale view) |
| `output/channel_green.png` | Green channel |
| `output/channel_red.png` | Red channel |
| `output/comparison.png` | Side-by-side: original ↔ annotated |

### References

* [OpenCV Python docs](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
* [OpenCV GitHub](https://github.com/opencv/opencv)
