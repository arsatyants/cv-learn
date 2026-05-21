## Module 12 — YOLO Object Detection

**YOLO** (You Only Look Once) frames object detection as a single regression
problem — one forward pass produces all bounding boxes and class probabilities
simultaneously.  No region proposals, no two-stage pipeline.

### How YOLO Works

```
Input image (640×640)
  ↓
Backbone (CSPDarknet / EfficientRep)  — extracts feature pyramid
  ↓
Neck (PAN / FPN)  — combines multi-scale features
  ↓
Detection heads (3 scales: 80×80, 40×40, 20×20)
  ↓
Output tensor: [batch, num_anchors, 5 + num_classes]
               5 = tx, ty, tw, th, objectness
```

### Grid & Anchor Boxes

The image is divided into an **S×S grid**.  Each cell predicts B boxes via
**anchor boxes** — pre-defined shapes (e.g. tall-narrow for people,
wide-short for cars).  The network predicts offsets from each anchor.

```
output = [tx, ty, tw, th, confidence] + [class_score × C]
bx = sigmoid(tx) + cx   (cell offset)
by = sigmoid(ty) + cy
bw = anchor_w × exp(tw)
bh = anchor_h × exp(th)
```

### Non-Maximum Suppression (NMS)

After decoding all predictions, many boxes overlap the same object.
NMS keeps only the highest-scoring box and suppresses others with IoU > threshold.

```python
def nms(boxes, scores, iou_thresh=0.45, score_thresh=0.25):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep  = []
    while order:
        i = order.pop(0)
        if scores[i] < score_thresh: break
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep
```

### cv2.dnn Preprocessing (YOLO blob)

```python
blob = cv2.dnn.blobFromImage(
    image,
    scalefactor = 1/255.0,    # normalise pixels to [0,1]
    size        = (640, 640), # YOLO input size
    mean        = (0, 0, 0),  # no mean subtraction for YOLO
    swapRB      = True,       # BGR → RGB
    crop        = False       # letterbox, not crop
)
net.setInput(blob)
output = net.forward()        # shape: (1, num_det, 5+classes) for YOLOv5
```

### YOLOv8 (ultralytics) Quick Start

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

# Inference (downloads yolov8n.pt ~6 MB automatically)
model   = YOLO("yolov8n.pt")
results = model("image.jpg")
results[0].show()           # display
results[0].save("out.jpg")  # save annotated

# Video
for result in model("video.mp4", stream=True):
    frame = result.plot()
    cv2.imshow("YOLO", frame)
```

### Training on Custom Data

```
dataset/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt      ← YOLO format: class cx cy w h (normalised)
  labels/val/*.txt
data.yaml:
  nc: 2
  names: ["cat", "dog"]
```

```python
model = YOLO("yolov8n.pt")          # start from pretrained
model.train(data="data.yaml", epochs=50, imgsz=640, batch=16)
model.val()                          # evaluate mAP
model.export(format="onnx")          # deploy
```

### YOLO Version Comparison

| Model | mAP50 (COCO) | Speed (ms/img A100) | Size |
|-------|-------------|---------------------|------|
| YOLOv5n | 45.7 | 6.3 | 1.9 MB |
| YOLOv8n | 52.9 | 1.47 | 3.2 MB |
| YOLOv8s | 61.8 | 2.66 | 11 MB |
| YOLOv8m | 67.2 | 5.86 | 26 MB |
| YOLOv8x | 72.7 | 13.4 | 87 MB |

### Files

| File | Description |
|------|-------------|
| `yolo_demo.py` | Grid diagram, NMS from scratch, inference simulation, label vis |
| `yolov8_usage.py` | Full ultralytics usage patterns (detection/seg/pose/train/export) |

### Running

```bash
python3 yolo_demo.py
# For real inference with a model:
pip install ultralytics
python3 yolov8_usage.py  # requires yolov8n.pt (auto-downloaded)
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/yolo_grid_diagram.png` | S×S grid, responsible cell, GT box, anchor boxes |
| `output/nms_demo.png` | 8 raw detections → 3 kept after NMS |
| `output/yolo_inference_sim.png` | Decoded + NMS boxes drawn on test image |
| `output/yolo_label_format.png` | YOLO .txt label format visualised |

### References

* [YOLOv1 paper (Redmon 2016)](https://arxiv.org/abs/1506.02640)
* [YOLOv8 docs](https://docs.ultralytics.com/)
* [YOLO series overview](https://github.com/ultralytics/ultralytics)
* [Roboflow YOLO tutorial](https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/)
