import numpy as np
import cv2
import time

H, W = 1000, 1000
img = np.random.rand(H, W).astype(np.float32)

t0 = time.time()
for _ in range(10):
    M = np.float32([[1, 0, 10], [0, 1, 10]])
    cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)
print("warpAffine x10:", (time.time()-t0)*1000)

mask = np.random.randint(0, 2, (H, W)).astype(np.float32)
t0 = time.time()
nonzero = mask > 0
img[nonzero] /= mask[nonzero]
img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
print("average blend:", (time.time()-t0)*1000)

t0 = time.time()
M = cv2.getRotationMatrix2D((W/2, H/2), 45, 1.0)
for _ in range(3):
    cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)
print("imrotate x3:", (time.time()-t0)*1000)

