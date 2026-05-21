## Module 08 — Face Detection & Matching

### Haar Cascade Classifier

A **Haar Cascade** is a machine-learned classifier trained to detect objects
in images.  Viola-Jones (2001) trained cascades of simple Haar-like features.
OpenCV ships pre-trained cascades for faces, eyes, smiles, etc.

```python
cascade  = cv2.CascadeClassifier(cv2.data.haarcascades +
                                  "haarcascade_frontalface_default.xml")
faces    = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                    minNeighbors=5, minSize=(30,30))
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)
```

**Parameters explained:**

| Parameter | Effect |
|-----------|--------|
| `scaleFactor` | How much image is shrunk each pass (1.05 = 5% per level) |
| `minNeighbors` | Higher → fewer false positives but may miss faces |
| `minSize` | Ignore detections smaller than this |

### Template Matching

Slides a small template image over the source and scores overlap.

```python
result             = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
_, score, _, loc   = cv2.minMaxLoc(result)
# loc is the top-left corner of the best match
```

| Method | Best for |
|--------|----------|
| `TM_CCOEFF_NORMED` | General purpose (score 0–1) |
| `TM_SQDIFF_NORMED` | Squared difference (lower = better) |
| `TM_CCORR_NORMED` | Cross-correlation |

### ORB Face Matching

For comparing two images of the same face (lighting change, slight angle),
extract ORB descriptors from both and match with Hamming distance.

```python
orb = cv2.ORB_create(nfeatures=500)
kp1, d1 = orb.detectAndCompute(face1, None)
kp2, d2 = orb.detectAndCompute(face2, None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)
```

For production face recognition use `face_recognition`, DeepFace, or
OpenCV's `cv2.face` module (EigenFace, FisherFace, LBPH).

### Files

| File | Description |
|------|-------------|
| `face_detection.py` | Haar face+eye detection, template matching, ORB matching |

### Running

```bash
python3 face_detection.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/face_detection.png` | Face (green) and eyes (blue) bounding boxes |
| `output/face_detection_lenient.png` | Lenient pass — more candidate regions |
| `output/template_match.png` | Template search result (eye region) |
| `output/orb_face_matching.png` | ORB descriptor matching between two brightness variants |

### References

* [Haar Cascades](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html)
* [Template Matching](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html)
* [Viola-Jones paper](https://www.cs.cmu.edu/~efros/courses/LBMV07/Papers/viola-cvpr-01.pdf)
