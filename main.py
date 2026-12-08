from pathlib import Path
import numpy as np
import cv2

import homografia

imgs = []
for file in Path().glob("./exemplos/a/*"):
    imgs.append(cv2.imread(file))

img0 = imgs[0]
img1 = imgs[2]

H, inliers_img = homografia.acha_homografia(img0, img1, "ORB")
print(f"Homografia: {H}")

warped0, warped1, mask0, mask1 = homografia.transforma_imagens(img0, img1, H)

#mascara para aplicar o blending
mascara_warped = cv2.erode(mask1, (3,3), iterations=3)
dist = cv2.distanceTransform(mascara_warped, cv2.DIST_L2, 3)

aux = 50 #nivel de "suavidade" na borda entre as img
alpha = np.clip(dist / aux, 0, 1)
alpha = alpha[:, :, np.newaxis]

# cv2.namedWindow("alpha", cv2.WINDOW_NORMAL)
# cv2.imshow("alpha", alpha)

#mistura
out = np.zeros_like(warped0)
out = warped0.astype(np.float32) * (1 - alpha) + warped1.astype(np.float32) * alpha
# out[mask1] = warped1[mask0]
out = out.astype(np.uint8)

cv2.namedWindow("out", cv2.WINDOW_NORMAL)
cv2.imshow("out", out)
cv2.waitKey()
cv2.destroyAllWindows()
