#!/usr/bin/env python3
"""
Module 11 - CNN for Object Detection & Classification
=======================================================
Part A: Understand CNN architecture (forward pass visualisation)
Part B: Train a classifier using sklearn MLP on HOG features (fast, realistic)
Part C: Use OpenCV DNN module to load and run inference with a pretrained model

Why not pure-NumPy backprop with full convolution?
  → On CPU-only hardware the training loop is impractically slow.
  → In production you use PyTorch / TensorFlow / ONNX; OpenCV wraps those
    via the DNN module for efficient inference.
"""
import cv2
import numpy as np
import os
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)

# ── Part A: Manual Forward Pass (no training — illustrate CNN layers) ────────
print("=" * 60)
print("PART A: CNN Layer Visualisation (manual forward pass)")
print("=" * 60)

def make_sample(label):
    img = np.zeros((32,32), dtype=np.float32)
    if label == 0:
        cx,cy = np.random.randint(8,24), np.random.randint(8,24)
        cv2.circle(img,(cx,cy), np.random.randint(5,11), 1.0, -1)
    else:
        x1,y1 = np.random.randint(2,12), np.random.randint(2,12)
        cv2.rectangle(img,(x1,y1),(min(x1+np.random.randint(8,18),30),
                                   min(y1+np.random.randint(8,18),30)),1.0,-1)
    img += np.random.randn(32,32).astype(np.float32)*0.05
    return np.clip(img,0,1)

# Define edge-detection kernels (like a conv layer would learn)
kernels = {
    "horiz_edge": np.array([[-1,-1,-1],[2,2,2],[-1,-1,-1]], np.float32),
    "vert_edge":  np.array([[-1,2,-1],[-1,2,-1],[-1,2,-1]], np.float32),
    "diag_edge":  np.array([[-1,-1,2],[-1,2,-1],[2,-1,-1]], np.float32),
    "blur":       np.ones((3,3),np.float32)/9,
}

sample_circle = make_sample(0)
sample_rect   = make_sample(1)

# Forward through "conv" layer + ReLU + MaxPool
for shape_name, img in [("circle",sample_circle),("rectangle",sample_rect)]:
    row_orig = cv2.resize((img*255).astype(np.uint8),(80,80),
                           interpolation=cv2.INTER_NEAREST)
    row_maps = [row_orig]
    for kname, kernel in kernels.items():
        # Conv (filter2D does 2-d correlation)
        fmap = cv2.filter2D(img, cv2.CV_32F, kernel)
        fmap_relu = np.maximum(0, fmap)
        # MaxPool 2×2
        h,w = fmap_relu.shape
        pool = fmap_relu[:h//2*2,:w//2*2].reshape(h//2,2,w//2,2).max(axis=(1,3))
        # Normalise for display
        norm = (pool - pool.min())/(pool.max()-pool.min()+1e-9)
        disp = cv2.resize((norm*255).astype(np.uint8),(80,80),
                           interpolation=cv2.INTER_NEAREST)
        row_maps.append(disp)
    strip = np.hstack(row_maps)
    # Add labels
    labelled = np.zeros((strip.shape[0]+20, strip.shape[1]), np.uint8)
    labelled[20:] = strip
    cv2.putText(labelled,f"{shape_name}: orig | horiz | vert | diag | blur",
                (5,14),cv2.FONT_HERSHEY_SIMPLEX,0.4,(200),1)
    cv2.imwrite(os.path.join(OUT,f"layer_vis_{shape_name}.png"),labelled)
    print(f"  Saved layer visualisation for {shape_name}")

# ── Part B: HOG + MLP Classifier ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART B: HOG Features + MLP Classifier (sklearn)")
print("=" * 60)

def extract_hog(img_f32):
    """Extract HOG descriptor from 32×32 float image."""
    img_u8 = (img_f32*255).astype(np.uint8)
    img_u8 = cv2.resize(img_u8,(32,32))
    hog = cv2.HOGDescriptor(
        _winSize=(32,32), _blockSize=(8,8), _blockStride=(4,4),
        _cellSize=(4,4), _nbins=9
    )
    desc = hog.compute(img_u8)
    return desc.ravel()

N = 1000
labels_all = np.array([i%2 for i in range(N)])
np.random.shuffle(labels_all)
X_all = np.stack([make_sample(l) for l in labels_all])
print(f"  Generating {N} samples and extracting HOG features...")
X_hog = np.stack([extract_hog(x) for x in X_all])
print(f"  HOG feature vector length: {X_hog.shape[1]}")

split  = int(0.8*N)
Xtr,Xte = X_hog[:split], X_hog[split:]
ytr,yte = labels_all[:split], labels_all[split:]

# MLP classifier (equivalent to FC layers after conv feature extraction)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp",    MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=200,
        random_state=42,
        verbose=False,
        early_stopping=True,
        n_iter_no_change=10,
    ))
])

print("  Training MLP on HOG features...")
pipe.fit(Xtr, ytr)

train_acc = pipe.score(Xtr, ytr)*100
test_acc  = pipe.score(Xte, yte)*100
preds     = pipe.predict(Xte)
print(f"\n  Train accuracy: {train_acc:.1f}%")
print(f"  Test  accuracy: {test_acc:.1f}%")
print("\n" + classification_report(yte, preds, target_names=["circle","rectangle"]))

# Confusion matrix image
cm = confusion_matrix(yte, preds)
cm_img = np.ones((120,240,3),np.uint8)*245
labels_cm = ["Circle","Rectangle"]
cv2.putText(cm_img,"Pred→ Circle  Rect",(5,18),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,0),1)
for ri in range(2):
    cv2.putText(cm_img,f"{labels_cm[ri]:10s}",(5,45+ri*35),
                cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,0),1)
    for ci in range(2):
        val = cm[ri,ci]
        color = (0,180,0) if ri==ci else (0,0,180)
        cv2.putText(cm_img,f"{val:5d}",(120+ci*55,45+ri*35),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
cv2.imwrite(os.path.join(OUT,"confusion_matrix.png"),cm_img)

# Training loss curve from MLP
mlp = pipe.named_steps["mlp"]
loss_curve = mlp.loss_curve_
curve_h,curve_w = 200, max(len(loss_curve)*6,100)
curve_img = np.ones((curve_h,curve_w,3),np.uint8)*245
lmin,lmax = min(loss_curve),max(loss_curve)
pts = [(int(i/(len(loss_curve)-1)*(curve_w-20))+10,
        int((1-(v-lmin)/(lmax-lmin+1e-9))*(curve_h-30))+15)
       for i,v in enumerate(loss_curve)]
for i in range(1,len(pts)):
    cv2.line(curve_img,pts[i-1],pts[i],(180,60,0),2)
cv2.putText(curve_img,f"Loss curve  final={loss_curve[-1]:.4f}",
            (5,12),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,0),1)
cv2.putText(curve_img,f"Acc={test_acc:.1f}%  Epochs={len(loss_curve)}",
            (5,25),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,0),1)
cv2.imwrite(os.path.join(OUT,"training_curve.png"),curve_img)

# ── Part C: OpenCV DNN module ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART C: OpenCV DNN Module (loading pretrained models)")
print("=" * 60)
print("""
  cv2.dnn lets you load and run inference on models trained in:
    • Caffe (.prototxt + .caffemodel)
    • TensorFlow (.pb)
    • ONNX  (.onnx)  ← recommended modern format
    • Darknet (YOLO .cfg + .weights)
    • PyTorch → export to ONNX → cv2.dnn.readNetFromONNX()

  Typical inference pipeline:
""")
print("""    # 1. Load model
    net = cv2.dnn.readNetFromONNX("model.onnx")

    # 2. Preprocess image → blob
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor = 1.0/255.0,   # normalise to [0,1]
        size        = (224, 224),   # model input size
        mean        = (0.485*255, 0.456*255, 0.406*255),  # ImageNet mean
        swapRB      = True,         # BGR→RGB
        crop        = False
    )

    # 3. Forward pass
    net.setInput(blob)
    output = net.forward()          # shape depends on model

    # 4. Decode output
    class_id = output.argmax()
    confidence = output[0, class_id]
""")

print("""  Backend options (set before inference):
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)   # GPU
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
""")

# ── Part D: Inference on test samples using our trained pipeline ──────────────
print("=" * 60)
print("PART D: Inference on new samples with trained pipeline")
print("=" * 60)
CLASSES = ["circle","rectangle"]
results_grid = []
for true_label in [0,0,1,1]:
    img = make_sample(true_label)
    feat = extract_hog(img).reshape(1,-1)
    pred_label = pipe.predict(feat)[0]
    pred_proba = pipe.predict_proba(feat)[0]
    status = "OK" if pred_label==true_label else "WRONG"
    print(f"  true={CLASSES[true_label]:12s}  pred={CLASSES[pred_label]:12s}  "
          f"conf={pred_proba.max():.2f}  {status}")
    vis = cv2.resize((img*255).astype(np.uint8),(80,80),
                      interpolation=cv2.INTER_NEAREST)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    color = (0,180,0) if pred_label==true_label else (0,0,220)
    cv2.rectangle(vis,(0,0),(79,79),color,2)
    cv2.putText(vis,CLASSES[pred_label][:4],(2,14),
                cv2.FONT_HERSHEY_SIMPLEX,0.4,color,1)
    results_grid.append(vis)

cv2.imwrite(os.path.join(OUT,"inference_results.png"),np.hstack(results_grid))
print(f"\nAll outputs saved to {OUT}/")
