
# ──────────────────────────────────────────────────────────────────────────────
# YOLO v8 — DETECTION (requires: pip install ultralytics)
# ──────────────────────────────────────────────────────────────────────────────
from ultralytics import YOLO

# Load pretrained model (downloads ~6 MB on first run)
model = YOLO("yolov8n.pt")    # n=nano, s=small, m=medium, l=large, x=xlarge

# ── Inference on image ──────────────────────────────────────────────────────
results = model("image.jpg")               # or model(frame) for video
for result in results:
    boxes   = result.boxes.xyxy.numpy()    # [N, 4] x1,y1,x2,y2
    confs   = result.boxes.conf.numpy()    # [N] confidence
    cls_ids = result.boxes.cls.numpy()     # [N] class ids
    names   = result.names                 # {0:"person", 1:"bicycle", ...}

    for box, conf, cls in zip(boxes, confs, cls_ids):
        print(f"{names[int(cls)]:15s}  conf={conf:.2f}  box={box.astype(int)}")

    # Save annotated image
    result.save("output.jpg")

# ── Batch inference on video ────────────────────────────────────────────────
cap = cv2.VideoCapture("video.mp4")
while True:
    ok, frame = cap.read()
    if not ok: break
    results = model(frame, verbose=False)
    annotated = results[0].plot()           # draws boxes, labels, masks
    cv2.imshow("YOLO", annotated)
    if cv2.waitKey(1) == ord("q"): break

# ── Training on custom data ─────────────────────────────────────────────────
# 1. Prepare dataset in YOLO format:
#    dataset/
#      images/train/*.jpg
#      images/val/*.jpg
#      labels/train/*.txt    (one line per box: class cx cy w h  normalised)
#      labels/val/*.txt
#    data.yaml:
#      path: dataset/
#      train: images/train
#      val:   images/val
#      nc: 2
#      names: ["cat", "dog"]

# 2. Fine-tune from pretrained weights
model = YOLO("yolov8n.pt")
results = model.train(
    data     = "data.yaml",
    epochs   = 50,
    imgsz    = 640,
    batch    = 16,
    name     = "my_detector",
    device   = "cpu",          # or 0 for GPU
    patience = 10,             # early stopping
)

# 3. Evaluate
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.3f}")

# 4. Export to ONNX for deployment
model.export(format="onnx", imgsz=640, simplify=True)
# → best.onnx   load with: cv2.dnn.readNetFromONNX("best.onnx")

# ── YOLO Label Format (one .txt per image) ───────────────────────────────────
# <class_id>  <cx>  <cy>  <width>  <height>   (all normalised 0–1)
# 0  0.512  0.431  0.234  0.312
# 1  0.720  0.350  0.140  0.210

# ── Object Segmentation ──────────────────────────────────────────────────────
model_seg = YOLO("yolov8n-seg.pt")
results_seg = model_seg("image.jpg")
for r in results_seg:
    masks = r.masks.data.numpy()   # [N, H, W] binary masks per object

# ── Pose Estimation ─────────────────────────────────────────────────────────
model_pose = YOLO("yolov8n-pose.pt")
results_pose = model_pose("image.jpg")
for r in results_pose:
    keypoints = r.keypoints.xy.numpy()  # [N, 17, 2] for COCO 17-point skeleton
