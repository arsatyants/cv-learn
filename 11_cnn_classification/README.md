## Module 11 — CNN for Object Detection & Classification

### What is a CNN?

A **Convolutional Neural Network** stacks layers that progressively extract
higher-level features from raw pixels.

```
Input image
  ↓ Conv layer  — learnable filters slide over the image (edge detectors, etc.)
  ↓ ReLU        — non-linearity (zero out negatives)
  ↓ MaxPool     — downsample: keep strongest activation in each 2×2 block
  ↓  … repeated N times …
  ↓ Flatten     — turn feature maps into a 1-D vector
  ↓ FC layers   — standard MLP classifier
  ↓ Softmax     — probability over classes
```

### Layer by Layer

#### Convolution

```python
# Using cv2.filter2D (equivalent to one conv filter)
kernel = np.array([[-1,-1,-1],
                   [ 2, 2, 2],
                   [-1,-1,-1]], np.float32)   # horizontal edge detector
fmap = cv2.filter2D(img, cv2.CV_32F, kernel)
```

In a trained CNN each filter is learned from data.
A 3×3 filter has 9 learnable weights; a typical first layer has 32–64 filters.

#### MaxPool

```python
# Halve spatial dimensions, keep strongest activation
fmap_2d.reshape(H//2, 2, W//2, 2).max(axis=(1,3))
```

#### HOG (Histogram of Oriented Gradients)

A hand-crafted feature that captures edge directions in small cells.
Used here as a substitute for learned conv features — fast, interpretable,
and extremely effective for simple shapes.

```python
hog  = cv2.HOGDescriptor(_winSize=(32,32), _blockSize=(8,8),
                          _blockStride=(4,4), _cellSize=(4,4), _nbins=9)
desc = hog.compute(img_uint8).ravel()   # → fixed-length float vector
```

### Training Pipeline (sklearn)

```python
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp",    MLPClassifier(hidden_layer_sizes=(128,64), activation="relu",
                              max_iter=200, early_stopping=True)),
])
pipe.fit(X_train_hog, y_train)
acc = pipe.score(X_test_hog, y_test)
```

### OpenCV DNN Module

For production inference, export your PyTorch/Keras model to ONNX and
load it with OpenCV's zero-dependency DNN backend:

```python
net  = cv2.dnn.readNetFromONNX("model.onnx")
blob = cv2.dnn.blobFromImage(img, 1/255.0, (224,224),
                              mean=(0.485*255, 0.456*255, 0.406*255),
                              swapRB=True)
net.setInput(blob)
probs = net.forward()
class_id = probs.argmax()
```

Supported formats: **ONNX, Caffe, TensorFlow, Darknet (YOLO), TFLite**.

### Results (this module)

| Metric | Value |
|--------|-------|
| HOG descriptor length | 1764 |
| Architecture | HOG → Scaler → MLP(128→64→2) |
| Train accuracy | 99.9% |
| Test accuracy  | 100.0% |
| Classes | circle, rectangle |

### Files

| File | Description |
|------|-------------|
| `cnn_train_infer.py` | Layer vis, HOG extraction, MLP training, eval, DNN API guide, inference |

### Running

```bash
python3 cnn_train_infer.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/layer_vis_circle.png` | Conv feature maps for a circle |
| `output/layer_vis_rectangle.png` | Conv feature maps for a rectangle |
| `output/dataset_samples.png` | 5 circles (top) + 5 rectangles (bottom) |
| `output/training_curve.png` | MLP loss curve over training epochs |
| `output/confusion_matrix.png` | Predicted vs true labels |
| `output/inference_results.png` | 4 test samples with bounding colour (green=correct) |

### References

* [cs231n CNN notes](https://cs231n.github.io/convolutional-networks/)
* [HOG paper (Dalal & Triggs)](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)
* [OpenCV DNN module](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
* [ONNX export from PyTorch](https://pytorch.org/docs/stable/onnx.html)
