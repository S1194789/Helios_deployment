import numpy as np
import cv2

from blueview_ros.core.processing.normalization import Normalizer
from blueview_ros.core.processing.polar import cree_eventail_fls_reg, cree_eventail_fls_irr
from scipy.interpolate import RegularGridInterpolator


class MosaicBuilder:

    def __init__(self, cfg, normalizer: Normalizer, src):
        self._scfg       = cfg.source
        self._mcfg       = cfg.mosaic
        self._ncfg       = cfg.navigation
        self._normalizer = normalizer
        self._src        = src

    # ------------------------------------------------------------------ #
    # external call functions
    # ------------------------------------------------------------------ #

    def mosaic_FLS_nav_init_function(self, iping_deb, cap_ROV, info):
        Nping_mos = int(self._mcfg.Nping_mos)
        pas       = int(self._mcfg.pas)

        dist_min_sonar_echant, dist_max_sonar_echant = self._dist_min_max(info)

        img_FLS_tout      = [None] * Nping_mos
        img_FLS_mask_tout = [None] * Nping_mos

        if self._src is None or not hasattr(self._src, 'read_ping'):
            print("[mosaic] Real-time mode, skipping file preload.")
            return img_FLS_tout, img_FLS_mask_tout

        compteur = 0

        for iping in range(iping_deb, iping_deb + (Nping_mos - 1) * pas, pas):
            img = self._preprocess_ping(
                iping, dist_min_sonar_echant, dist_max_sonar_echant, info, crop=True
            )
            if img is None: continue

            compteur += 1
            img_FLS, img_FLS_mask = self._ping_imgFLS(img, iping, cap_ROV, info)

            img_FLS_tout[compteur - 1]      = img_FLS
            img_FLS_mask_tout[compteur - 1] = img_FLS_mask

        return img_FLS_tout, img_FLS_mask_tout

    def mosaic_FLS_nav_function(self, img_FLS_tout, img_FLS_mask_tout, iping_deb, iping_fin,
                            depx_cum, depy_cum, cap_ROV, cap_cable, info):
        import time

        dist_min_sonar_echant, dist_max_sonar_echant = self._dist_min_max(info)

        depx_seg = depx_cum[iping_deb : iping_fin + 1]
        depy_seg = depy_cum[iping_deb : iping_fin + 1]
        excur_x  = int(np.ceil(np.max(depx_seg) - np.min(depx_seg))) if len(depx_seg) > 0 else 0
        excur_y  = int(np.ceil(np.max(depy_seg) - np.min(depy_seg))) if len(depy_seg) > 0 else 0

        # ── [A] last ping processing ────────────────────────────────────────
        t_a = time.perf_counter()

        if self._src is None or not hasattr(self._src, 'read_ping'):
            img_FLS      = img_FLS_tout[-1]
            img_FLS_mask = img_FLS_mask_tout[-1]
        else:
            img = self._preprocess_ping(
                iping_fin, dist_min_sonar_echant, dist_max_sonar_echant, info, crop=False
            )
            img_FLS, img_FLS_mask = self._ping_imgFLS(img, iping_fin, cap_ROV, info)
            img_FLS_tout[-1]      = img_FLS
            img_FLS_mask_tout[-1] = img_FLS_mask

        if img_FLS is None:
            return (None, None, None, img_FLS_tout, img_FLS_mask_tout,
                    [0,0,0,0], (0,0), [],
                    0.0, 0.0, None,
                    None, None, 0.0, 0.0, 0.0)

        flag_FLS_mos = int(self._mcfg.flag_FLS_mos)

        if flag_FLS_mos == 0:
            excur_x, excur_y = 0, 0
            H_padded, W_padded = img_FLS.shape[0], img_FLS.shape[1]
        else:
            H_padded = img_FLS.shape[0] + 2 * excur_y
            W_padded = img_FLS.shape[1] + 2 * excur_x

        img_FLS_mos      = np.zeros((H_padded, W_padded), dtype=np.float32)
        img_FLS_mask_mos = np.zeros((H_padded, W_padded), dtype=np.float32)

        # ── [B] cumulative blending loop ─────────────────────────────────────
        t_b = time.perf_counter()
        apex_list = []

        if flag_FLS_mos == 0:
            img_FLS_mos      = img_FLS
            img_FLS_mask_mos = img_FLS_mask
            H_fls_orig = img_FLS.shape[0] // 2
            W_fls_orig = img_FLS.shape[1]
            apex_list = [(W_fls_orig / 2.0, float(H_fls_orig - 1))]

        else:
            blend_mode = self._mcfg.get('blend_mode', 'average')

            for k in range(len(img_FLS_tout)):
                img_k = img_FLS_tout[k]
                if img_k is None:
                    continue

                H_fls_orig = img_k.shape[0] // 2
                W_fls_orig = img_k.shape[1]

                depx_encours = depx_cum[iping_deb + k] - depx_cum[iping_deb]
                depy_encours = depy_cum[iping_deb + k] - depy_cum[iping_deb]

                # pad 없이 tx/ty에 excur offset 직접 포함
                tx = depx_encours + excur_x
                ty = -depy_encours + excur_y

                M = np.float32([[1, 0, tx], [0, 1, ty]])
                img_k = cv2.warpAffine(
                    img_k, M, (W_padded, H_padded),   # 출력 크기만 padded size로
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                mask_k = (img_k > 0).astype(np.float32)

                apex_col_k = (W_fls_orig / 2.0) + excur_x + depx_encours
                apex_row_k = (H_fls_orig - 1)   + excur_y - depy_encours
                apex_list.append((apex_col_k, apex_row_k))

                if blend_mode == 'max':
                    np.maximum(img_FLS_mos, img_k, out=img_FLS_mos)
                    np.maximum(img_FLS_mask_mos, mask_k, out=img_FLS_mask_mos)
                else:
                    img_FLS_mos      += img_k
                    img_FLS_mask_mos += mask_k

            if blend_mode == 'average':
                nonzero = img_FLS_mask_mos > 0
                img_FLS_mos[nonzero] /= img_FLS_mask_mos[nonzero]
                img_FLS_mos = np.nan_to_num(img_FLS_mos, nan=0.0, posinf=0.0, neginf=0.0)

        img_FLS_mos_display = img_FLS_mos.copy()

        # ── [C] detection limit + rotation + crop ────────────────────────
        t_c = time.perf_counter()

        if int(self._mcfg.opt_reduit_img_detec) == 1:
            img_FLS_mos, img_FLS_mask_mos = self._apply_detection_limit(
                img_FLS_mos, img_FLS_mask_mos, info.dx
            )

        if int(self._mcfg.flag_rotate_cable) == 1:
            angle               = -90.0 + cap_cable
            img_FLS_mos         = imrotate(img_FLS_mos,         angle)
            img_FLS_mos_display = imrotate(img_FLS_mos_display, angle)
            img_FLS_mask_mos    = imrotate(img_FLS_mask_mos,    angle)
            img_FLS_mask_mos    = (img_FLS_mask_mos > 0).astype(np.float32)

            cx    = W_padded / 2.0
            cy    = H_padded / 2.0
            rad   = np.radians(angle)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            rotated = []
            for (col, row) in apex_list:
                dc = col - cx
                dr = row - cy
                new_col = cx + cos_a * dc - sin_a * dr
                new_row = cy + sin_a * dc + cos_a * dr
                rotated.append((new_col, new_row))
            apex_list = rotated

        lims_mos = [0, img_FLS_mos.shape[0], 0, img_FLS_mos.shape[1]]
        H_full   = img_FLS_mos.shape[0]
        W_full   = img_FLS_mos.shape[1]

        img_before_crop = img_FLS_mos.copy()

        if int(self._mcfg.icrop_mos) == 1:
            rows, cols = np.where(img_FLS_mask_mos > 0)
            if len(rows) > 0 and len(cols) > 0:
                imini = int(rows.min())
                imaxi = int(rows.max()) + 1
                jmini = int(cols.min())
                jmaxi = int(cols.max()) + 1
                img_FLS_mos         = img_FLS_mos[imini:imaxi, jmini:jmaxi]
                img_FLS_mos_display = img_FLS_mos_display[imini:imaxi, jmini:jmaxi]
                img_FLS_mask_mos    = img_FLS_mask_mos[imini:imaxi, jmini:jmaxi]
                lims_mos            = [imini, imaxi, jmini, jmaxi]

        # ── [D] crop inverse + mean Apex ────────────────────────────────
        imini, imaxi, jmini, jmaxi = lims_mos
        apex_list = [
            (col - jmini, row - imini)
            for col, row in apex_list
        ]

        if len(apex_list) > 0:
            apex_col_mean = float(np.mean([a[0] for a in apex_list]))
            apex_row_mean = float(np.mean([a[1] for a in apex_list]))
        else:
            apex_col_mean = img_FLS_mos.shape[1] / 2.0
            apex_row_mean = img_FLS_mos.shape[0] / 2.0

        # ── [E] polar transform ───────────────────────────────────────
        flag_polar = int(self._mcfg.get('flag_polar', 0))
        if flag_polar == 1:
            apex_col_bc = apex_col_mean + jmini
            apex_row_bc = apex_row_mean + imini
            img_polar, img_polar_mask, theta_min, theta_max, r_max = self._cartesian_to_polar(
                img_before_crop, apex_col_bc, apex_row_bc, info.dx
            )
        else:
            img_polar, img_polar_mask = None, None
            theta_min, theta_max, r_max = 0.0, 0.0, 0.0

        t_d = time.perf_counter()

        print(f"[mosaic] last_ping={1000*(t_b-t_a):.0f}ms  "
              f"blend_loop={1000*(t_c-t_b):.0f}ms  "
              f"post={1000*(t_d-t_c):.0f}ms  "
              f"total={1000*(t_d-t_a):.0f}ms")

        img_det_display = img_FLS_mos
        img_det_mask    = img_FLS_mask_mos
        img_son_display = img_FLS_mos_display

        return (img_det_display, img_det_mask, img_son_display,
                img_FLS_tout, img_FLS_mask_tout, lims_mos, (H_full, W_full),
                apex_list, apex_col_mean, apex_row_mean, img_before_crop,
                img_polar, img_polar_mask, theta_min, theta_max, r_max)


    # ------------------------------------------------------------------ #
    # Common internal functions
    # ------------------------------------------------------------------ #

###-------- detection limit apply --------###
    def _apply_detection_limit(self, img_FLS_mos: np.ndarray, img_FLS_mask_mos: np.ndarray, dx: float):
        dist_min_detec = float(self._mcfg.dist_min_detec)
        dist_max_detec = float(self._mcfg.dist_max_detec)
        rayon_int = int(np.floor(dist_min_detec / dx + 0.5))
        rayon_ext = int(np.floor(dist_max_detec / dx + 0.5))
        # 각각 최소 거리와 최대 거리를 픽셀 단위로 변환한 값
        H, W = img_FLS_mask_mos.shape

        x_img = np.linspace(-W / 2.0, W / 2.0, W)
        y_img = np.linspace(-H / 2.0, H / 2.0, H)
        #이미지의 x축, y축 좌표를 생성
        X_img, Y_img = np.meshgrid(x_img, y_img)
        #각 중심에서의 거리를 계산
        R_img = np.sqrt(X_img ** 2 + Y_img ** 2)
        img_FLS_mask_detect = np.ones_like(img_FLS_mask_mos)
        img_FLS_mask_detect[R_img <= rayon_int] = 0.0
        img_FLS_mask_detect[R_img >= rayon_ext] = 0.0

        img_FLS_mos      = img_FLS_mos      * img_FLS_mask_detect
        img_FLS_mask_mos = img_FLS_mask_mos * img_FLS_mask_detect

        return img_FLS_mos, img_FLS_mask_mos

### --------- ping img preprocessing --------###
    def _preprocess_ping(self, iping, dist_min_sonar_echant, dist_max_sonar_echant, info, crop=True):
        frame = self._src.read_ping(iping)
        if frame is None or frame.img is None:
            return None
        
        img = frame.img.copy()
        img = self._normalizer.type_converter(img)

        flag_norm = int(self._normalizer._ncfg.flag_norm_globale)

        if crop:
            img[:dist_min_sonar_echant, :] = 0.0
            img = img[:dist_max_sonar_echant, :]

            if flag_norm == 1:
                img_pournorm = self._normalizer.shape_converter(
                    self._normalizer._img_pournorm, img.shape
                )
                img = self._normalizer.apply_normalization(img, img_pournorm)

        else:
            if flag_norm == 1:
                img_pournorm = self._normalizer.shape_converter(
                    self._normalizer._img_pournorm, img.shape
                )
                img = self._normalizer.apply_normalization(img, img_pournorm)

            img[:dist_min_sonar_echant, :] = 0.0
            img[dist_max_sonar_echant :, :] = 0.0
        return img

### --------- ping img conversion from polar to cartesian -------###

    def _ping_imgFLS(self, img, iping, cap_ROV, info):
        # img FLS = rotated cartesian image by cap_ROV
        delta_cap_FLS = float(self._ncfg.delta_cap_FLS)
        resol         = info.dx
        # 1. polar to cartesian
        if not info.flag_theta_irregulier:
            img_FLS = cree_eventail_fls_reg(
                img, info.theta_ouv, info.offset, resol
            )
        else:
            img_FLS = cree_eventail_fls_irr(
                img, info.theta, info.offset, resol
            )

        # 소나 센서(Apex) 중심 회전: 
        # vstack으로 이미지가 2배가 되었으므로, 원점은 이미지의 정중앙(H, W/2)에 위치합니다.
        H_orig, W_orig = img_FLS.shape[:2]  # vstack 전의 높이, 너비
        img_FLS = np.vstack([img_FLS, np.zeros_like(img_FLS)])
        
        # vstack 후 Apex 위치는 정확히 (H_orig-1, W_orig/2) 입니다.
        # (OpenCV center는 (x, y) 순서이므로 (W_orig/2, H_orig-1))
        # 가로가 열이고 width, 세로가 행이자 height
        sonar_center = (W_orig / 2.0, float(H_orig - 1))
        # 방어용 코드 cap idx
        cap_idx = min(iping, len(cap_ROV) - 1) # 만약 iping 이 길이보다 크면 마지막값 사용 
        # MATLAB 원본 공식을 따름: angle = -cap_ROV + delta_cap_FLS
        # 주의: delta_cap_FLS가 양수이면 반시계방향(Port), 음수이면 시계방향(Starboard) 회전입니다.
        angle   = -float(cap_ROV[cap_idx]) + delta_cap_FLS
        img_FLS = imrotate(img_FLS, angle, center=sonar_center)

        img_FLS_mask = np.zeros_like(img_FLS)
        img_FLS_mask[img_FLS > 0] = 1.0
        img_FLS = img_FLS.astype(np.float32)  # ← 추가
        img_FLS_mask = img_FLS_mask.astype(np.float32)
        return img_FLS, img_FLS_mask

### --------- ping img min max distance for mosaic --------###

    def _dist_min_max(self, info):
        resol          = info.dx
        dist_min_sonar = self._mcfg.dist_min_sonar
        dist_max_sonar = self._mcfg.dist_max_sonar

        dist_min_sonar_echant = int(np.floor(float(dist_min_sonar) / resol + 0.5))

        if str(dist_max_sonar).lower() in ('max', 'end') or int(dist_max_sonar) == -1:
            dist_max_sonar_echant = info.nbrange
        else:
            dist_max_sonar_echant = int(np.floor(float(dist_max_sonar) / resol + 0.5))

        return dist_min_sonar_echant, dist_max_sonar_echant

### --------- cartesian to polar --------###
    def _cartesian_to_polar(self, img, apex_col, apex_row, dx, nr=1000, ntheta=1000):
        H, W = img.shape
        COL, ROW = np.meshgrid(np.arange(W), np.arange(H))
        DC = COL - apex_col
        DR = ROW - apex_row

        R_grid     = np.sqrt(DC**2 + DR**2) * dx
        THETA_grid = np.degrees(np.arctan2(DR, DC))

        mask = img > 0
        if mask.sum() == 0:
            return (np.zeros((nr, ntheta), dtype=np.float32),
                    np.zeros((nr, ntheta), dtype=np.float32),
                    0.0, 0.0, 0.0)

        r_max     = float(R_grid[mask].max())
        theta_min = float(THETA_grid[mask].min())
        theta_max = float(THETA_grid[mask].max())

        r_axis     = np.linspace(0, r_max, nr)
        theta_axis = np.linspace(theta_min, theta_max, ntheta)

        THETA_mesh, R_mesh = np.meshgrid(theta_axis, r_axis)
        r_px   = R_mesh / dx
        dc_map = r_px * np.cos(np.radians(THETA_mesh))
        dr_map = r_px * np.sin(np.radians(THETA_mesh))

        col_map = (apex_col + dc_map).astype(np.float32)  # map1
        row_map = (apex_row + dr_map).astype(np.float32)  # map2

        # cv2.remap
        img_polar = cv2.remap(
            img.astype(np.float32), col_map, row_map,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0
        )

        img_polar_mask = (img_polar > 0).astype(np.float32)

        return img_polar, img_polar_mask, theta_min, theta_max, r_max

    # ------------------------------------------------------------------ #
    # image translate and rotate
    # ------------------------------------------------------------------ #

    def _imtranslate(self, img: np.ndarray, tx: float, ty: float) -> np.ndarray:
        """MATLAB: imtranslate(img, [tx, ty])"""
        H, W = img.shape[:2]
        M = np.float32([[1, 0, tx], [0, 1, ty]]) # tx ty 만큼 밀어라
        
        return cv2.warpAffine(
            img, M, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

def imrotate(img: np.ndarray, angle_deg: float, center: tuple = None) -> np.ndarray:
    """MATLAB: imrotate(img, angle_deg, 'bilinear', 'crop') — 크기 보존 이미지 회전"""
    H, W = img.shape[:2]
    if center is None:
        center = (W / 2.0, H / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        img, M, (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )