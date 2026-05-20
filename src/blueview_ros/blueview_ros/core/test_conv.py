import numpy as np
import cv2
import time
from scipy.signal import fftconvolve

img = np.random.rand(800, 1292).astype(np.float32)
kern = np.random.rand(15, 396).astype(np.float32)

t0 = time.time()
c1 = cv2.filter2D(img, -1, kern, borderType=cv2.BORDER_REPLICATE)
print("filter2D:", (time.time()-t0)*1000)

t0 = time.time()
c2 = fftconvolve(img, kern, mode='same')
print("fftconvolve:", (time.time()-t0)*1000)

