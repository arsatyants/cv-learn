#!/usr/bin/env python3
"""
Module 06 - Image Features & SIFT
====================================
Harris corners, FAST, ORB, SIFT keypoints and descriptors.
Feature matching between two views of the same scene.
"""
import cv2
import numpy as np
import os

IMG = os.path.join(os.path.dirname(__file__), "../images/shapes.png")
OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

img  = cv2.imread(IMG)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ------------------------------------------------------------------
# Helper: draw keypoints, return image
# ------------------------------------------------------------------
def draw_kp(base_img, kps, color=(0, 255, 0)):
    out = base_img.copy()
    for kp in kps:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r = max(2, int(kp.size / 2))
        cv2.circle(out, (x, y), r, color, 1)
        angle = kp.angle * np.pi / 180
        ex, ey = int(x + r * np.cos(angle)), int(y + r * np.sin(angle))
        cv2.line(out, (x, y), (ex, ey), color, 1)
    return out

# ------------------------------------------------------------------
# 1. Harris Corner Detector
# ------------------------------------------------------------------
gray_f = np.float32(gray)
harris = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=0.04)
harris_dilated = cv2.dilate(harris, None)
harris_vis = img.copy()
harris_vis[harris_dilated > 0.01 * harris_dilated.max()] = [0, 0, 255]
cv2.imwrite(os.path.join(OUT, "harris_corners.png"), harris_vis)
n_harris = (harris_dilated > 0.01 * harris_dilated.max()).sum()
print(f"Harris corners  : {n_harris:4d} pixels marked")

# ------------------------------------------------------------------
# 2. FAST keypoints
# ------------------------------------------------------------------
fast = cv2.FastFeatureDetector_create(threshold=20)
kp_fast = fast.detect(gray, None)
fast_vis = draw_kp(img, kp_fast, (0, 200, 255))
cv2.imwrite(os.path.join(OUT, "fast_keypoints.png"), fast_vis)
print(f"FAST keypoints  : {len(kp_fast):4d}")

# ------------------------------------------------------------------
# 3. ORB — binary descriptor, fast and free
# ------------------------------------------------------------------
orb = cv2.ORB_create(nfeatures=500)
kp_orb, desc_orb = orb.detectAndCompute(gray, None)
orb_vis = cv2.drawKeypoints(img, kp_orb, None,
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite(os.path.join(OUT, "orb_keypoints.png"), orb_vis)
print(f"ORB keypoints   : {len(kp_orb):4d}  descriptor shape: {desc_orb.shape}")

# ------------------------------------------------------------------
# 4. SIFT — scale + rotation invariant, float descriptor
# ------------------------------------------------------------------
sift = cv2.SIFT_create(nfeatures=300)
kp_sift, desc_sift = sift.detectAndCompute(gray, None)
sift_vis = cv2.drawKeypoints(img, kp_sift, None,
                              flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite(os.path.join(OUT, "sift_keypoints.png"), sift_vis)
print(f"SIFT keypoints  : {len(kp_sift):4d}  descriptor shape: {desc_sift.shape}")

# ------------------------------------------------------------------
# 5. Feature matching: SIFT descriptors, BFMatcher + ratio test
# ------------------------------------------------------------------
# Synthesise a rotated + slightly noisy second view
M_rot = cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), 20, 0.9)
img2  = cv2.warpAffine(img, M_rot, (img.shape[1], img.shape[0]))
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

kp2, desc2 = sift.detectAndCompute(gray2, None)

bf = cv2.BFMatcher(cv2.NORM_L2)
raw_matches = bf.knnMatch(desc_sift, desc2, k=2)

# Lowe's ratio test
good = [m for m, n in raw_matches if m.distance < 0.75 * n.distance]
print(f"\nSIFT matching   : {len(raw_matches)} raw pairs → {len(good)} good matches (ratio test 0.75)")

match_vis = cv2.drawMatches(img, kp_sift, img2, kp2, good[:40], None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(os.path.join(OUT, "sift_matches.png"), match_vis)

# ------------------------------------------------------------------
# 6. Homography from SIFT matches
# ------------------------------------------------------------------
if len(good) >= 4:
    src_pts = np.float32([kp_sift[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt     for m in good]).reshape(-1,1,2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = mask.ravel().sum() if mask is not None else 0
    print(f"  Homography inliers: {inliers}/{len(good)}")

    # Draw bounding box from original onto matched image
    h, w = img.shape[:2]
    corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
    if H is not None:
        transformed = cv2.perspectiveTransform(corners, H)
        img2_box = img2.copy()
        cv2.polylines(img2_box, [np.int32(transformed)], True, (0,255,0), 3)
        cv2.imwrite(os.path.join(OUT, "homography_result.png"), img2_box)
        print("  Homography result saved")

print(f"\nOutputs saved to {OUT}/")
