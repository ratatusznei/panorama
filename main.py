from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import cv2

import homografia

def panorama(args, img0, img1, mask_img0=None):
    H, inliers_img = homografia.acha_homografia(img0, img1, args.feature_detector, args.max_features, args.min_inliers)
    if H is None:
        return img0, mask_img0, False
    #print(f"Homografia: {H}")

    warped0, warped1, mask0, mask1 = homografia.transforma_imagens(img0, img1, H, mask_img0)

    #mascara para aplicar o blending
    aux = 500000 #nivel de "suavidade" na borda entre as img

    mascara_warped = mask1
    dist = cv2.distanceTransform(mascara_warped, cv2.DIST_L2, 3) 
    alpha = np.clip(dist / aux, 0, 1)
    alpha = alpha[:, :, np.newaxis]

    mascara_warped = mask0
    dist = cv2.distanceTransform(mascara_warped, cv2.DIST_L2, 3) 
    beta = np.clip(dist / aux, 0, 1)
    beta = beta[:, :, np.newaxis]

    #mistura
    out = np.zeros_like(warped0)
    out = (warped0.astype(np.float32) * beta + warped1.astype(np.float32) * alpha) / (beta+alpha + 1e-10)
    # out[mask1] = warped1[mask0]
    out = out.astype(np.uint8)
    return out, mask0 | mask1, True

def main():
    parser = ArgumentParser()
    parser.add_argument("dir", nargs=1, help="Pasta com as fotos")
    parser.add_argument("-f", "--feature-detector", choices=["SIFT", "ORB"], default="SIFT", help="Detector de features para fazer o matching")
    parser.add_argument("-i", "--min-inliers", type=float, default=24, help="Número mínimo de inliers para considerar a homografia válida")
    parser.add_argument("-m", "--max-features", type=int, default=5000, help="Número máximo de features para detectar")
    args = parser.parse_args()

    # aqui vai salvar as imagens com o nome do arquivo junto na lista
    imgs = []
    files = sorted((p for p in Path(args.dir[0]).iterdir() if p.is_file()), key=lambda p: p.name) 
    print("Combinando imagens:")
    for file in files:
        print(f"  {file}")
        imgs.append((cv2.imread(file), file))

    c = len(imgs) // 2
    other_imgs = [*imgs[c+1:], *imgs[:c][::-1]]
    
    out, mask = imgs[c][0], None
    for img, file in other_imgs:
        # cv2.namedWindow("img1", cv2.WINDOW_NORMAL)
        # cv2.namedWindow("img2", cv2.WINDOW_NORMAL)
        # cv2.imshow("img1", out)
        # cv2.imshow("img2", img)
        print(f"Combinando imagem {file}...")
        out, mask, ok = panorama(args, out, img, mask)
        if not ok:
            print(f"Erro ao cominar imagem {file}")
        
    cv2.namedWindow("out", cv2.WINDOW_NORMAL)
    cv2.imshow("out", out)
    # cv2.imwrite("out.jpg", out)
    cv2.waitKey()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
