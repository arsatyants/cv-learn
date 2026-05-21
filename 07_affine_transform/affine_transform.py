import cv2, numpy as np, os

IMG = os.path.expanduser("~/code/cv-learn/images/checkerboard.png")
OUT = os.path.expanduser("~/code/cv-learn/07_affine_transform/output")
os.makedirs(OUT, exist_ok=True)
img = cv2.imread(IMG)
h, w = img.shape[:2]

def label(img, text):
    out = img.copy()
    cv2.rectangle(out,(0,0),(out.shape[1],30),(0,0,0),-1)
    cv2.putText(out,text,(5,22),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),1)
    return out

results = {}

tx,ty=50,30
M=np.float32([[1,0,tx],[0,1,ty]])
results["1_translation"]=label(cv2.warpAffine(img,M,(w,h)),f"Translation ({tx},{ty})")
print("Translation OK")

M=cv2.getRotationMatrix2D((w//2,h//2),30,1.0)
results["2_rotation"]=label(cv2.warpAffine(img,M,(w,h)),"Rotation 30deg")
print("Rotation OK")

M=np.float32([[1.5,0,0],[0,1.5,0]])
results["3_scaling"]=label(cv2.warpAffine(img,M,(w,h)),"Scale 1.5x")
print("Scaling OK")

M=np.float32([[1,0.3,0],[0,1,0]])
results["4_shear"]=label(cv2.warpAffine(img,M,(w,h)),"Shear x=0.3")
print("Shear OK")

src=np.float32([[50,50],[200,50],[50,200]])
dst=np.float32([[10,100],[250,60],[100,250]])
M=cv2.getAffineTransform(src,dst)
r=cv2.warpAffine(img,M,(w,h))
for p in dst: cv2.circle(r,tuple(p.astype(int)),6,(0,0,255),-1)
results["5_affine_3pt"]=label(r,"Affine from 3 pts")
print("Affine 3pt OK")

src4=np.float32([[80,80],[320,80],[320,320],[80,320]])
dst4=np.float32([[0,0],[w,0],[w,h],[0,h]])
M=cv2.getPerspectiveTransform(src4,dst4)
results["6_perspective"]=label(cv2.warpPerspective(img,M,(w,h)),"Perspective warp")
print("Perspective OK")

doc=np.float32([[60,100],[340,80],[360,320],[40,330]])
tgt=np.float32([[0,0],[400,0],[400,400],[0,400]])
M=cv2.getPerspectiveTransform(doc,tgt)
results["7_doc_dewarp"]=label(cv2.warpPerspective(img,M,(400,400)),"Doc de-warp")
print("Dewarp OK")

for name,out_img in results.items():
    cv2.imwrite(os.path.join(OUT,f"{name}.png"),out_img)

def t(k): return cv2.resize(results[k],(200,200))

row1 = np.hstack([t("1_translation"),t("2_rotation"),t("3_scaling"),t("4_shear")])
row2 = np.hstack([t("5_affine_3pt"),t("6_perspective"),t("7_doc_dewarp"),cv2.resize(img,(200,200))])
cv2.imwrite(os.path.join(OUT,"montage.png"),np.vstack([row1,row2]))
print(f"All outputs saved to {OUT}/")
