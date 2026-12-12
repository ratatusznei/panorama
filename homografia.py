import numpy as np
import cv2

def acha_homografia(img0, img1, features="SIFT", max_features=0, min_inliers=0.5):
    if features == "SIFT":
        detector = cv2.SIFT_create(
            nfeatures=max_features,
            nOctaveLayers=3,
            contrastThreshold=0.04,
            edgeThreshold=10,
            sigma=1.6,
        )
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)

    elif features == "ORB":
        detector = cv2.ORB_create(
            nfeatures=max_features,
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

    num_inliers = np.count_nonzero(inlier_mask)
    if num_inliers < min_inliers:
        print(f"Homografia não encontrada, muitos poucos inliers! Encontrados {num_inliers}/{len(inlier_mask)}")
        return None, None

    inliers_img = cv2.drawMatches(
        img0, kp0,
        img1, kp1,
        inlier_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return H, inliers_img

def transforma_imagens(img0, img1, H, mask_img0=None):
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    # cantos das imagens originais no panorama
    cantos0 = np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]]).reshape(-1, 1, 2)
    cantos1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    cantos1 = cv2.perspectiveTransform(cantos1, H)
    
    todos_cantos = np.concatenate([cantos1, cantos0], axis=0).reshape(-1, 2)
    x_min, y_min = np.floor(todos_cantos.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(todos_cantos.max(axis=0)).astype(int)

    new_w = int(x_max - x_min)
    new_h = int(y_max - y_min)

    # translação para x, y negativos
    T = np.array([[1, 0, -x_min],
                  [0, 1, -y_min],
                  [0, 0,  1    ]], dtype=np.float64)

    # warpPerspective com novo tamanho
    warped0 = cv2.warpPerspective(img0, T, (new_w, new_h))
    warped1 = cv2.warpPerspective(img1, T @ H, (new_w, new_h))

    if mask_img0 is None:
        mask_img0 = np.ones(img0.shape[:2], np.uint8)
    mask0 = cv2.warpPerspective(mask_img0, T, (new_w, new_h))
    mask1 = cv2.warpPerspective(np.ones(img1.shape[:2], np.uint8), T @ H, (new_w, new_h))

    return warped0, warped1, mask0, mask1

