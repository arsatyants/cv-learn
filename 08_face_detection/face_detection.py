#!/usr/bin/env python3
"""
Module 08 - Face Detection & Face Matching
============================================
Haar cascade face detection.
Eye detection within detected faces.
Template matching for object search.
ORB-based face-region descriptor matching across two images.
"""
import cv2
import numpy as np
import os

IMG     = os.path.join(os.path.dirname(__file__), "../images/portrait.png")
OUT     = os.path.join(os.path.dirname(__file__), "output")
CASCADE = cv2.data.haarcascades
os.makedirs(OUT, exist_ok=True)

img  = cv2.imread(IMG)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ------------------------------------------------------------------
# 1. Haar Cascade — face detector
# ------------------------------------------------------------------
face_cascade = cv2.CascadeClassifier(CASCADE + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(CASCADE + "haarcascade_eye.xml")

# Detect faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=3,
    minSize=(30, 30),
    flags=cv2.CASCADE_SCALE_IMAGE,
)

face_vis = img.copy()
print(f"Faces detected: {len(faces)}")

for (x, y, fw, fh) in faces:
    cv2.rectangle(face_vis, (x,y), (x+fw, y+fh), (0, 255, 0), 3)
    roi_gray = gray[y:y+fh, x:x+fw]
    roi_color = face_vis[y:y+fh, x:x+fw]

    # Detect eyes inside face ROI
    eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
    print(f"  Face at ({x},{y}) {fw}×{fh} — eyes found: {len(eyes)}")
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(roi_color, (ex,ey), (ex+ew, ey+eh), (255, 0, 0), 2)

cv2.imwrite(os.path.join(OUT, "face_detection.png"), face_vis)

# ------------------------------------------------------------------
# 2. More lenient detection pass (try to catch synthetic face)
# ------------------------------------------------------------------
faces2 = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.01,
    minNeighbors=1,
    minSize=(20, 20),
)
print(f"Lenient detection: {len(faces2)} regions")

face_vis2 = img.copy()
for (x,y,fw,fh) in faces2:
    cv2.rectangle(face_vis2,(x,y),(x+fw,y+fh),(0,128,255),2)
cv2.imwrite(os.path.join(OUT, "face_detection_lenient.png"), face_vis2)

# ------------------------------------------------------------------
# 3. Template matching — find eye region
# ------------------------------------------------------------------
# Crop the eye area manually as template
eye_template = gray[175:215, 205:250]
result = cv2.matchTemplate(gray, eye_template, cv2.TM_CCOEFF_NORMED)
_, max_val, _, max_loc = cv2.minMaxLoc(result)
th, tw = eye_template.shape
tmpl_vis = img.copy()
cv2.rectangle(tmpl_vis, max_loc, (max_loc[0]+tw, max_loc[1]+th), (0,0,255), 2)
cv2.rectangle(tmpl_vis, (205,175), (250,215), (0,255,255), 1)  # original position
cv2.imwrite(os.path.join(OUT, "template_match.png"), tmpl_vis)
print(f"\nTemplate match: score={max_val:.3f}  found at {max_loc}")

# ------------------------------------------------------------------
# 4. ORB face-region descriptor matching across two images
# ------------------------------------------------------------------
# Create second image: slightly brightness shifted face
img2 = np.clip(img.astype(int) + 30, 0, 255).astype(np.uint8)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create(nfeatures=300)
kp1, d1 = orb.detectAndCompute(gray,  None)
kp2, d2 = orb.detectAndCompute(gray2, None)

if d1 is not None and d2 is not None:
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)
    matches = sorted(matches, key=lambda m: m.distance)[:30]
    match_img = cv2.drawMatches(img, kp1, img2, kp2, matches, None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(os.path.join(OUT, "orb_face_matching.png"), match_img)
    print(f"ORB matching: {len(matches)} good matches (brightness shift)")

print(f"\nOutputs saved to {OUT}/")
