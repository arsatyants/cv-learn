# Computer Vision with OpenCV — Python Course

<div align="center">
  <img width="120px" src="https://opencv.org/wp-content/uploads/2022/05/OpenCV_logo_black_.png" alt="OpenCV Logo"/>
  <h3>Practical Computer Vision from Zero to YOLO</h3>
  <p><b>A hands-on course covering core OpenCV concepts through production techniques.
  All code examples are in Python, all outputs are tested and saved as images.</b></p>
  <br>
  <img src="https://img.shields.io/badge/Language-Python%203-blue" />
  <img src="https://img.shields.io/badge/OpenCV-4.13-green" />
  <img src="https://img.shields.io/badge/Tested-Raspberry%20Pi%205-red" />
  <img src="https://img.shields.io/badge/Code-Runnable-brightgreen" />
</div>

---

## Setup

```bash
git clone <this-repo> cv-learn
cd cv-learn
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python-headless numpy matplotlib scikit-learn pillow
```

All modules are self-contained. Run any script directly:

```bash
cd 01_introduction && python3 intro.py
```

---

## Table of Contents

| # | Module | Topics | Script |
|---|--------|--------|--------|
| 01 | [Introduction](01_introduction/) | Image I/O, properties, pixels, channels, drawing | `intro.py` |
| 02 | [Color Spaces](02_color_spaces/) | BGR→Gray/HSV/LAB/YCrCb, colour masking | `color_spaces.py` |
| 03 | [Histogram & Filtering](03_histogram_filtering/) | Histograms, CLAHE, box/Gauss/median/bilateral, morphology | `histogram_filtering.py` |
| 04 | [Edge Detection](04_edge_detection/) | Sobel, Laplacian, Canny, edge overlay | `edge_detection.py` |
| 05 | [Quantization](05_quantization/) | Uniform quantization, k-means palette, PSNR | `quantization.py` |
| 06 | [Features & SIFT](06_features_sift/) | Harris, FAST, ORB, SIFT, Lowe ratio test, homography | `features_sift.py` |
| 07 | [Affine Transform](07_affine_transform/) | Translation, rotation, scale, shear, perspective, de-warp | `affine_transform.py` |
| 08 | [Face Detection](08_face_detection/) | Haar cascades, eye detection, template match, ORB matching | `face_detection.py` |
| 09 | [Object Tracking](09_object_tracking/) | MOG2/KNN bg-sub, contour tracker, MeanShift, CAMShift, MIL | `object_tracking.py` |
| 10 | [Optical Flow](10_optical_flow/) | Lucas-Kanade sparse, Farneback dense, HSV colour-coded vis | `optical_flow.py` |
| 11 | [CNN Classification](11_cnn_classification/) | CNN layers, HOG+MLP (100% acc), OpenCV DNN API | `cnn_train_infer.py` |
| 12 | [YOLO](12_yolo/) | Grid/anchors, NMS from scratch, cv2.dnn blob, YOLOv8 training | `yolo_demo.py` |

---

## Module Highlights

### 01 — Introduction
Read images, inspect shape/dtype, split BGR channels, draw text/shapes/circles.
Output: channel visualisations, annotated portrait, side-by-side comparison.

### 02 — Color Spaces
`cv2.cvtColor` to all major spaces. HSV masking isolates exact colours regardless
of brightness — green block identified with 30,000 / 30,000 pixels matched.

### 03 — Histogram & Filtering
Global equalisation doubles standard deviation (12→73). Bilateral filter blurs
flat areas while preserving edges. Morphological strip: binary→erode→dilate→open→close.

### 04 — Edge Detection
Sobel gradient magnitude, Laplacian zero-crossing, Canny with 3 threshold pairs.
Edge overlay paints Canny edges red on the original colour image.

### 05 — Quantization
Uniform vs k-means palettes at 2/4/8/16/32 levels. PSNR comparison shows
k-means outperforms uniform (optimal colour placement). 3-way comparison strip.

### 06 — Features & SIFT
Harris (182 corners), FAST (16 kp), ORB (68 kp / 32-byte descriptor),
SIFT (40 kp / 128-float descriptor). Lowe ratio test → RANSAC homography,
8 inliers draw bounding box on rotated view.

### 07 — Affine Transform
7 transforms on a checkerboard: translation, rotation, scale, shear,
3-point affine, perspective warp, document de-warp. 4×2 montage.

### 08 — Face Detection
Haar cascade finds 1 face + 2 eyes in synthetic portrait.
Template match: score=1.000. ORB cross-image matching with brightness shift.

### 09 — Object Tracking
MOG2 background subtraction, contour tracker with trajectory trail,
MeanShift + CAMShift colour-histogram trackers, MIL discriminative tracker.

### 10 — Optical Flow
LK sparse: 8 seed corners tracked across 19 frames with colour trails.
Farneback dense: per-pixel flow encoded as HSV colour wheel (hue=direction, val=magnitude).
Arrow overlay and motion magnitude bar chart.

### 11 — CNN Classification
CNN layer visualisation (conv→ReLU→MaxPool maps). HOG feature extraction
(1764-dim) + MLP(128→64→2) achieves **100% test accuracy** on circles vs rectangles.
Full OpenCV DNN module API with ONNX inference pattern.

### 12 — YOLO
S=8 grid diagram with anchor boxes. NMS from scratch: 8 boxes → 3 kept.
Full decode + NMS pipeline with cv2.dnn blob preprocessing.
Complete YOLOv8 annotated usage: detection, video, training, export to ONNX.

---

## Concepts Map

```
Pixels & Arrays ──► Color Spaces ──► Histograms
       │                                  │
       ▼                                  ▼
   Filtering ────────────────────► Edge Detection
       │                                  │
       ▼                                  ▼
   Morphology          Features & Descriptors (SIFT/ORB)
                                          │
            Transforms ◄──────────────────┤
            (Affine/Perspective)          │
                                          ▼
                              Matching → Homography
                                          │
       ┌───────────────────────┬──────────┘
       ▼                       ▼
  Face Detection           Tracking
  (Haar / Template)     (BgSub / MeanShift / MIL)
       │                       │
       └──────────┬────────────┘
                  ▼
           Optical Flow
           (LK / Farneback)
                  │
                  ▼
         CNN → HOG+MLP → YOLO
```

---

## References

* [OpenCV Python docs](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
* [OpenCV GitHub](https://github.com/opencv/opencv)
* [ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
* [Lowe SIFT paper](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
* [Viola-Jones face detection](https://www.cs.cmu.edu/~efros/courses/LBMV07/Papers/viola-cvpr-01.pdf)
* [Farneback optical flow](https://link.springer.com/chapter/10.1007/3-540-45103-X_50)
* [HOG paper](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)
