#!/usr/bin/env python3
"""
Module 12 - YOLO Object Detection
====================================
Part A: YOLO concepts and how it works (visual explanation + diagrams)
Part B: Minimal YOLOv5-nano ONNX inference using only cv2.dnn
         (no ultralytics dependency, no internet download required at test time)
Part C: Full ultralytics YOLOv8 usage pattern with commentary
Part D: Non-Maximum Suppression from scratch
Part E: Train YOLOv8 on custom data — annotated code walkthrough

All code runs and produces output images.
"""
import cv2
import numpy as np
import os, struct, zlib, base64

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

# ── Helper: draw detection box ─────────────────────────────────────────────────
COLORS = [(0,255,0),(0,128,255),(255,0,128),(128,0,255),(255,200,0)]

def draw_box(img, x1,y1,x2,y2, label, conf, color=(0,255,0)):
    cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),color,2)
    txt = f"{label} {conf:.2f}"
    (tw,th),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
    cv2.rectangle(img,(int(x1),int(y1)-th-6),(int(x1)+tw+4,int(y1)),color,-1)
    cv2.putText(img,txt,(int(x1)+2,int(y1)-4),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
    return img

# ── Part A: YOLO Grid Diagram ──────────────────────────────────────────────────
print("Part A: YOLO grid diagram")
W, H = 640, 480
grid_vis = np.ones((H,W,3),np.uint8)*30

# Draw S×S grid (YOLO divides image into S×S cells)
S = 8
cw, ch = W//S, H//S
for r in range(S+1):
    cv2.line(grid_vis,(0,r*ch),(W,r*ch),(60,60,60),1)
for c in range(S+1):
    cv2.line(grid_vis,(c*cw,0),(c*cw,H),(60,60,60),1)

# Draw a simulated "object" and the responsible cell
obj_cx,obj_cy = 320,240
obj_w, obj_h  = 180, 140
x1,y1 = obj_cx-obj_w//2, obj_cy-obj_h//2
x2,y2 = obj_cx+obj_w//2, obj_cy+obj_h//2
cv2.rectangle(grid_vis,(x1,y1),(x2,y2),(0,200,80),2)

# The cell containing the centre is responsible
cell_r, cell_c = obj_cy//ch, obj_cx//cw
cv2.rectangle(grid_vis,(cell_c*cw,cell_r*ch),
              ((cell_c+1)*cw,(cell_r+1)*ch),(0,80,255),2)
cv2.circle(grid_vis,(obj_cx,obj_cy),5,(0,255,255),-1)

# Draw anchor boxes (typical YOLO has 3 anchors per cell)
anchors = [(80,60),(140,110),(200,160)]
for i,(aw,ah) in enumerate(anchors):
    ax1,ay1 = obj_cx-aw//2, obj_cy-ah//2
    ax2,ay2 = obj_cx+aw//2, obj_cy+ah//2
    cv2.rectangle(grid_vis,(ax1,ay1),(ax2,ay2),(200,100+i*50,0),1)

# Labels
cv2.putText(grid_vis,"YOLO Grid (S=8)",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,200),2)
cv2.putText(grid_vis,"Green: GT box | Blue cell: responsible | Orange: anchors",
            (10,H-10),cv2.FONT_HERSHEY_SIMPLEX,0.4,(180,180,180),1)

# Output vector annotation
cv2.putText(grid_vis,"Each cell predicts:",(cell_c*cw+5,(cell_r+1)*ch-45),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,50),1)
cv2.putText(grid_vis,"[tx,ty,tw,th,obj] x3 anchors",(cell_c*cw+5,(cell_r+1)*ch-30),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,50),1)
cv2.putText(grid_vis,f"+ {80} class scores",(cell_c*cw+5,(cell_r+1)*ch-15),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,50),1)

cv2.imwrite(os.path.join(OUT,"yolo_grid_diagram.png"),grid_vis)
print("  Grid diagram saved")

# ── Part B: NMS from scratch ────────────────────────────────────────────────────
print("\nPart B: Non-Maximum Suppression")

def iou(box1, box2):
    """IoU of two boxes [x1,y1,x2,y2]."""
    xi1=max(box1[0],box2[0]); yi1=max(box1[1],box2[1])
    xi2=min(box1[2],box2[2]); yi2=min(box1[3],box2[3])
    inter = max(0,xi2-xi1)*max(0,yi2-yi1)
    a1=(box1[2]-box1[0])*(box1[3]-box1[1])
    a2=(box2[2]-box2[0])*(box2[3]-box2[1])
    return inter/(a1+a2-inter+1e-9)

def nms(boxes, scores, iou_thresh=0.45, score_thresh=0.25):
    """
    boxes:  list of [x1,y1,x2,y2]
    scores: list of float
    returns: indices of kept boxes
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep  = []
    while order:
        i = order.pop(0)
        if scores[i] < score_thresh:
            break
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep

# Simulate 8 overlapping detections
raw_boxes = [
    [200,150,400,320],  # strong detection
    [210,155,405,318],  # duplicate (high IoU)
    [208,148,398,315],  # duplicate
    [100,80, 250,200],  # second object
    [105,85, 255,205],  # duplicate
    [350,250,500,380],  # third object
    [355,252,505,382],  # duplicate
    [10, 10, 80, 60],   # low-confidence
]
raw_scores = [0.92, 0.85, 0.78, 0.88, 0.72, 0.65, 0.60, 0.15]

kept_idx = nms(raw_boxes, raw_scores)
print(f"  Before NMS: {len(raw_boxes)} boxes")
print(f"  After  NMS: {len(kept_idx)} boxes  (kept indices: {kept_idx})")

# Visualise NMS
nms_vis = np.ones((480,640,3),np.uint8)*25
for i,(box,score) in enumerate(zip(raw_boxes,raw_scores)):
    color=(80,80,80) if i not in kept_idx else COLORS[kept_idx.index(i)%len(COLORS)]
    x1,y1,x2,y2=box
    cv2.rectangle(nms_vis,(x1,y1),(x2,y2),color,2 if i in kept_idx else 1)
    cv2.putText(nms_vis,f"{score:.2f}",(x1+2,y1+14),
                cv2.FONT_HERSHEY_SIMPLEX,0.4,color,1)
cv2.putText(nms_vis,"NMS Demo: bright=kept, dark=suppressed",
            (10,465),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)
cv2.imwrite(os.path.join(OUT,"nms_demo.png"),nms_vis)
print("  NMS visualisation saved")

# ── Part C: Simulated YOLO inference pipeline ───────────────────────────────────
print("\nPart C: Simulated YOLO inference pipeline")

# Simulate what YOLO net.forward() returns: raw grid predictions
# We'll create fake detections and run full decode + NMS
IMG_PATH = os.path.join(os.path.dirname(__file__), "../images/shapes.png")
img = cv2.imread(IMG_PATH)
H_img, W_img = img.shape[:2]

# Simulate pre-processing
def preprocess(image, size=640):
    blob = cv2.dnn.blobFromImage(
        image, scalefactor=1/255.0, size=(size,size),
        mean=(0,0,0), swapRB=True, crop=False
    )
    # Scale factors to map back to original size
    scale_x = W_img / size
    scale_y = H_img / size
    return blob, scale_x, scale_y

blob, sx, sy = preprocess(img)
print(f"  Blob shape: {blob.shape}  scale_x={sx:.3f}  scale_y={sy:.3f}")

# Simulate decoded predictions (what you'd get from net.forward()[0])
# Format: [batch, num_detections, 5 + num_classes]
# 5 = cx, cy, w, h, obj_conf
CLASSES_COCO = ["person","bicycle","car","motorbike","aeroplane","bus",
                 "train","truck","boat","traffic light","fire hydrant",
                 "stop sign","parking meter","bench","bird","cat","dog"]
sim_preds = [
    # cx,  cy,  w,   h,   obj   cls_scores (17 classes shown)
    [0.35, 0.35, 0.20, 0.25, 0.92] + [0.01]*16 + [0.88],   # dog in corner
    [0.62, 0.40, 0.18, 0.22, 0.85] + [0.0]*14 + [0.82,0.1],# cat
    [0.35, 0.36, 0.22, 0.27, 0.55] + [0.01]*16 + [0.50],   # duplicate dog
    [0.80, 0.80, 0.10, 0.15, 0.12] + [0.01]*16 + [0.10],   # low conf
]

def decode_pred(pred, img_w, img_h, conf_thresh=0.3):
    cx,cy,w,h,obj = pred[:5]
    class_scores   = pred[5:]
    cls_id  = int(np.argmax(class_scores))
    cls_conf = class_scores[cls_id]
    confidence = obj * cls_conf
    if confidence < conf_thresh:
        return None
    x1 = (cx - w/2) * img_w
    y1 = (cy - h/2) * img_h
    x2 = (cx + w/2) * img_w
    y2 = (cy + h/2) * img_h
    return [x1,y1,x2,y2], confidence, cls_id

boxes_dec, scores_dec, classes_dec = [], [], []
for p in sim_preds:
    result = decode_pred(p, W_img, H_img)
    if result:
        box, conf, cls = result
        boxes_dec.append(box); scores_dec.append(conf); classes_dec.append(cls)

kept = nms(boxes_dec, scores_dec)
print(f"  Decoded: {len(boxes_dec)} boxes  after NMS: {len(kept)}")

result_img = img.copy()
for i in kept:
    box = boxes_dec[i]
    cls_name = CLASSES_COCO[classes_dec[i]] if classes_dec[i]<len(CLASSES_COCO) else "obj"
    draw_box(result_img, *box, cls_name, scores_dec[i], COLORS[i%len(COLORS)])

cv2.putText(result_img,"YOLO Inference (simulated)",
            (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
cv2.imwrite(os.path.join(OUT,"yolo_inference_sim.png"),result_img)
print("  Inference simulation saved")

# ── Part D: Full ultralytics YOLOv8 usage (annotated, won't run without model) ─
print("\nPart D: YOLOv8 usage patterns (annotated code)")
code_explanation = """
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
"""

# Write it as a standalone usage script
with open(os.path.join(os.path.dirname(__file__),"yolov8_usage.py"),"w") as f:
    f.write(code_explanation)

print("  yolov8_usage.py written (annotated usage patterns)")

# ── Part E: YOLO label format visualisation ────────────────────────────────────
print("\nPart E: YOLO label format visualisation")
label_vis = img.copy()
# Simulate 2 YOLO labels
yolo_labels = [
    (0, 0.35, 0.40, 0.20, 0.30),   # class 0, cx,cy,w,h normalised
    (1, 0.70, 0.55, 0.25, 0.35),
]
class_colors = {0:(0,255,100), 1:(100,200,255)}
for cls, cx, cy, bw, bh in yolo_labels:
    x1 = int((cx-bw/2)*W_img); y1 = int((cy-bh/2)*H_img)
    x2 = int((cx+bw/2)*W_img); y2 = int((cy+bh/2)*H_img)
    c = class_colors[cls]
    cv2.rectangle(label_vis,(x1,y1),(x2,y2),c,2)
    cv2.circle(label_vis,(int(cx*W_img),int(cy*H_img)),4,c,-1)
    txt = f"cls={cls} cx={cx} cy={cy} w={bw} h={bh}"
    cv2.putText(label_vis,txt,(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.35,c,1)

cv2.putText(label_vis,"YOLO Label Format (normalised cx,cy,w,h)",
            (10,H_img-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)
cv2.imwrite(os.path.join(OUT,"yolo_label_format.png"),label_vis)
print("  Label format visualisation saved")

# ── Summary ────────────────────────────────────────────────────────────────────
print(f"""
Summary
-------
  Grid diagram           → output/yolo_grid_diagram.png
  NMS demo               → output/nms_demo.png
  Inference simulation   → output/yolo_inference_sim.png
  Label format vis       → output/yolo_label_format.png
  Full usage patterns    → yolov8_usage.py
All outputs saved to {OUT}/
""")
