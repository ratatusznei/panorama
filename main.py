from pathlib import Path
import numpy as np
import cv2

#cv2.namedWindow("inliers", cv2.WINDOW_NORMAL)
#cv2.namedWindow("img0", cv2.WINDOW_NORMAL)
#cv2.namedWindow("warped", cv2.WINDOW_NORMAL)
cv2.namedWindow("out", cv2.WINDOW_NORMAL)

FEATURES = "SIFT"

imgs = []
for file in Path().glob("./exemplos/flower/*"):
    imgs.append(cv2.imread(file))

img0 = imgs[0]
img1 = imgs[2]

# acha features
if FEATURES == "SIFT":
    detector = cv2.SIFT_create(
        nfeatures=0,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10,
        sigma=1.6,
    )
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)

elif FEATURES == "ORB":
    detector = cv2.ORB_create(
        nfeatures=500,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        firstLevel=0,
        WTA_K=2,
        scoreType=cv2.ORB_HARRIS_SCORE,
        patchSize=31,
        fastThreshold=20,
    )
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


kp0, des0 = detector.detectAndCompute(img0, None)
kp1, des1 = detector.detectAndCompute(img1, None)

# computa homografia entre imagens
matches = matcher.match(des0, des1)

src_pts = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
dst_pts = np.float32([kp0[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 1.0)
inlier_matches = [m for m, keep in zip(matches, inlier_mask.ravel()) if keep]

if np.count_nonzero(inlier_mask) < 8*3:
    print("Homografia não encontrada, muitos poucos inliers!")
    exit(0)

print(f"Homografia: {H}")


inliers_img = cv2.drawMatches(
    img0, kp0,
    img1, kp1,
    inlier_matches, None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# faz o warp para jogar uma imagem em cima da outra
h, w = img0.shape[:2]
warped_img = cv2.warpPerspective(img1, H, (w, h))

#mascara para aplicar o blending
mascara_warped = cv2.warpPerspective(np.ones(img1.shape[:2], np.uint8), H, (w, h))
mascara_warped = cv2.erode(mascara_warped, (3,3), iterations=3)

dist = cv2.distanceTransform(mascara_warped, cv2.DIST_L2, 3)

aux = 50 #nivel de "suavidade" na borda entre as img
alpha = np.clip(dist / aux, 0, 1)
alpha = alpha[:, :, np.newaxis]
#cv2.imshow("alpha",alpha)

#mistura
out = img0.astype(np.float32) * (1 - alpha) + warped_img.astype(np.float32) * alpha
out = out.astype(np.uint8)

#cv2.imshow("inliers", inliers_img)
#cv2.imshow("img0", img0)
#cv2.imshow("warped", warped_img)
cv2.imshow("out", out)
cv2.waitKey()
cv2.destroyAllWindows()
