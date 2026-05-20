"""
processing/polar.py

Polar to Cartesian Transformation Module
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# sect2() map1/map2 cache
# if same sonar setting (im.shape, theta, r), secteur() + map calculation is reused.
# ---------------------------------------------------------------------------
cache_key = None   # (im.shape, len(theta), theta[0], theta[-1], r[-1])
map1      = None   # float32 (nx, ny) — col index in polar image
map2      = None   # float32 (nx, ny) — row index in polar image
xi        = None   # int array — valid cartesian row indices
yi        = None   # int array — valid cartesian col indices


# ---------------------------------------------------------------------------
# Secteur and sect2 Functions
# ---------------------------------------------------------------------------
# 극좌표를 카테시안으로 이동하는..
def secteur(L, H, R, A): # Length(pixel), Height(Pixel), Range(m), Angle(radian)
    """ [Func] Calculate valid fan pixels | Input: L,H,R,A | Output: xr, yr, rr, ar, ix """

    x, y = np.meshgrid(np.arange(1, L + 1), np.arange(1, H + 1), indexing='ij') # Create grid

    RangeCoef = R / L                                                          # pixel to meter
    r = np.sqrt(x**2+(y-(H/2))**2)*RangeCoef                       # Calculate radius
    a = np.arctan2(y-H/2,x)

    valid = (r < R) & (np.abs(a) < A / 2)
    
    # Pythonic 고속 부울린 인덱싱 (order='F' 제거, 캐시 최적화)
    return x[valid], y[valid], r[valid], a[valid], None

def sect2(im, theta, r): # theta and r is array of angle and range for each pixel in polar coordinate(r theta)
    """ [Func] Polar to Cartesian Interp | Input: im, theta, r | Output: Cartesian image """
    global cache_key, map1, map2, xi, yi

    ns0, nb0 = im.shape     # im is polar image with range and angle                                                   # Process: Get shape
    angle0 = np.max(theta) * np.pi / 180                                       # Process: Angle to rad
    range0 = np.max(r)                                                         # Process: Get max range

    nx = ns0            # 그냥 임의로 만든것뿐 의미없음cartesian image length (pixel)
    ny = 2 * nx         # cartesian image height (pixel)

    # ── 캐시 키: 소나 설정이 동일하면 secteur() + map 계산 생략 ──────── #
    key = (im.shape, len(theta), float(theta[0]), float(theta[-1]), float(r[-1]))

    if key != cache_key:
        xr, yr, rr, ar, _ = secteur(nx, ny, range0, angle0)
        # rr and ar is real angle and range data                      # Process: Map coordinates
        min_tetaL = -angle0/2
        max_tetaL = angle0/2
        # polar coordinates
        range_pts = (np.arange(1, ns0 + 1,1) * range0 / ns0)     #실제거리 적용 인덱스 전체거리를 픽셀로 나눠서 한픽셀이 몇미터인지 계산후 픽셀인덱스에 곱함              # Process: Range axis
        angle_pts = np.linspace(min_tetaL, max_tetaL, nb0)    # 원래 이미지 좌표축                 # Process: Angle axis
        # lin은 개수기반 arange는 step 기반인데 여기선 기본값 1

        xi = (xr - 1).astype(int)                                             # Process: Row indexing (-1: python starts from 0)
        yi = (yr - 1).astype(int)                                             # Process: Col indexing
        # rr ar은 새로만든 카테시안 이미지(좌표xr yr)에서 각 픽셀의 각도랑 거리

        # polar image axes: rows = range (ns0), cols = angle (nb0)
        # range_pts[i] = (i+1)*range0/ns0  →  src_row = rr*ns0/range0 - 1
        # angle_pts[j] = min_tetaL + j*(max_tetaL-min_tetaL)/(nb0-1)  →  src_col = (ar-min_tetaL)/(max_tetaL-min_tetaL)*(nb0-1)
        src_row = (rr * ns0 / range0 - 1).astype(np.float32)                 # range  → row idx in polar image
        src_col = ((ar - min_tetaL) / (max_tetaL - min_tetaL) * (nb0 - 1)).astype(np.float32)  # angle → col idx in polar image

        # map1 = x (col) coords, map2 = y (row) coords in source polar image
        # -1 초기값 → out-of-bounds → BORDER_CONSTANT(1.0)  (팬 밖 픽셀)
        map1 = np.full((nx, ny), -1.0, dtype=np.float32)                     # Process: Initial canvas (out-of-fan → 1.0)
        map2 = np.full((nx, ny), -1.0, dtype=np.float32)
        map1[xi, yi] = src_col                                              # Process: Fill valid pixel positions
        map2[xi, yi] = src_row

        cache_key = key                                                        # 캐시 갱신

    # ORIGINAL: interp = RegularGridInterpolator(
    #               (range_pts, angle_pts), im, method='linear',
    #               bounds_error=False, fill_value=1.0)
    #           values = interp(np.column_stack([rr, ar]))
    #           img = np.ones((nx, ny))
    #           img[xi, yi] = values
    img = cv2.remap(                                                           # Process: Pixel filling
        im.astype(np.float32), map1, map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=1.0
    ).astype(np.float32)

    return img


# ---------------------------------------------------------------------------
# Padding and Normalizing Functions
# ---------------------------------------------------------------------------
# input :  polar image (ns0,nb0), opening angle, offset, dx, theta_init(optional)
def _padding(img, ouverture, offset, dx, theta_init=None):
    """ [Internal] Padding and Vector setup | Input: img, params | Output: padded_img, theta, r_fls, original_max """

    nb_range, nb_voies = img.shape # nuimber of pixel
    original_max = float(np.max(img))    # for normalization                                      # Process: Store max val
    # width for padding ceil : 올림함수
    nb_voies2 = int(np.ceil(nb_voies / 2 * 90.0 / (ouverture / 2))) * 2
    nb_voies_ajout = (nb_voies2 - nb_voies) // 2
    #0으로 먼저 새 행렬 생성 후 원래이미지 붙임
    img_ajout = np.zeros((nb_range, nb_voies_ajout))
    img = np.hstack([img_ajout, img, img_ajout])                               # Process: Lateral padding

    nb_range_ajout = int(np.floor(offset / dx+0.5)) # 반올림
    pad_range = np.zeros((nb_range_ajout, img.shape[1]))
    img = np.vstack([pad_range, img])                                          # Process: Range padding

    if theta_init is None:# regular
        theta = np.linspace(0, 180, img.shape[1])     # 이미지 가로 패딩후라 새 길이 필요                          # Process: Reg angle build
    else:# irregular
        theta_min = float(np.min(theta_init)) + 90
        theta_max = float(np.max(theta_init)) + 90
        d_th = float(np.mean(np.diff(theta_init)))
        left  = np.linspace(0, theta_min - d_th, nb_voies_ajout)
        right = np.linspace(theta_max + d_th, 180, nb_voies_ajout)
        theta = np.concatenate([left, theta_init + 90.0, right])               # Process: Irr angle build
    # 각 픽셀이 실재 몇미터인지
    r_fls = np.linspace(0, img.shape[0] * dx, img.shape[0])                    # Process: Range vector build

    return img, theta, r_fls, original_max


def _normalize(img2, type_norm, original_max):
    """ [Internal] Normalization/Flip | Input: img2, type, max | Output: processed image """

    img2 = np.flipud(img2)      # 아래쪽 가까움 위에 멀게 하려고 플립                                               # Process: Vertical flip

    if type_norm == 1: # binary mask
        img2[img2 == 1.0] = 0.0         # 1이면 0으로
        img2[img2 > 0.0]  = 1.0         # 신호 잇는 부분이면 1로 이진화                            # Process: Mask binary
    else:
        img2 = np.maximum(0.0, img2 - 1.0)      # -1 for every values to make all values out of fan became 0 and get rid of the minus values
        max_img2 = float(np.max(img2))
        if max_img2 > 0.0 and original_max > 0.0:
            img2 = img2 / max_img2 * original_max                              # Process: Restore brightness

    return img2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def cree_eventail_fls_reg(img, ouverture, offset, dx,
                           nb_range=None, nb_voies=None):
    """ [Main] Regular Spacing FLS
    MATLAB: cree_eventail_fls_reg(img, ouverture, offset, dx)
    """
    # MATLAB: nb_range=size(img,1); nb_voies=size(img,2)
    if img is None:
        img_work = np.full((nb_range, nb_voies), 2.0)  # MATLAB: img=ones(nb_range,nb_voies).*2
        type_norm = 1                              # MATLAB: type_norm=1
    else:
        img_work = img.astype(np.float32)
        type_norm = 2                              # MATLAB: type_norm=2

    img_padded, theta, r_fls, original_max = _padding(
        img_work, ouverture, offset, dx # 좌표 패딩 완료한 깨끗한 폴라좌표 직사각형
    )
    img2 = sect2(img_padded, theta, r_fls) # 폴라를 카테시안으로 변환 여기서 팬모양으로 valid만 남김
    img2 = _normalize(img2, type_norm, original_max) # 패딩제거 노말라이즈

    return img2


def cree_eventail_fls_irr(img, theta_init, offset, dx,
                           nb_range=None, nb_voies=None):
    """ [Main] Irregular Spacing FLS | Input: img, theta_init, offset, dx | Output: Fan image """

    ouverture = float(np.max(theta_init) - np.min(theta_init))

    if img is None:
        img_work = np.full((nb_range, nb_voies), 2.0)
        type_norm = 1
    else:
        img_work = img.astype(np.float32)
        type_norm = 2

    img_padded, theta, r_fls, original_max = _padding(
        img_work, ouverture, offset, dx, theta_init=theta_init
    )                                                                          # Process: Padding step
    img2 = sect2(img_padded, theta, r_fls)                                     # Process: Transform step
    img2 = _normalize(img2, type_norm, original_max)                  # Process: Post-process step

    return img2
