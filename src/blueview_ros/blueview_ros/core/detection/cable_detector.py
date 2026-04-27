# detection/cable_detector.py

import numpy as np
import cv2
import scipy.ndimage
from skimage.measure import regionprops


class CableDetector:

    def __init__(self, cfg, template_manager):
        self._dcfg     = cfg.detection
        self._template = template_manager

    # ------------------------------------------------------------------ #
    # MAIN
    # ------------------------------------------------------------------ #

    def detect(self, img_det_display: np.ndarray, img_det_mask: np.ndarray,
               is_polar: bool = False,
               apex_col: float = 0.0, apex_row: float = 0.0,
               dx: float = 0.0, r_max: float = 0.0,
               theta_min: float = 0.0, theta_max: float = 0.0,
               jmini: float = 0.0, imini: float = 0.0,
               nr: int = 1000, ntheta: int = 1000):

        cable_conv = self._template.cable_conv

        img_FLS, H_init, W_init, pad_h, pad_w = self._fill_and_pad(
            img_det_display, img_det_mask, cable_conv
        )

        c = self._template_match(
            img_FLS, cable_conv, H_init, W_init, pad_h, pad_w
        )

        cc2, bb2, C_maxi, seuil = self.extract_detections(
            c, img_det_mask
        )

        if is_polar and len(cc2) > 0:
            cc2 = self._polar_to_cartesian(
                cc2, apex_col, apex_row, dx,
                r_max, theta_min, theta_max,
                nr, ntheta, jmini, imini
            )

        return cc2, bb2, C_maxi, c, seuil

    # ------------------------------------------------------------------ #
    # 1. fill + pad
    # ------------------------------------------------------------------ #

    def _fill_and_pad(self, img_FLS, img_det_mask, cable_conv):

        if np.any(img_det_mask > 0):
            moy = float(np.mean(img_FLS[img_det_mask > 0]))
        else:
            moy = 0.0

        temp = img_FLS.copy()
        temp[img_det_mask == 0] = moy
        img_FLS = temp

        H_init, W_init = img_FLS.shape

        pad_w = cable_conv.shape[1]
        pad_h = 10 * cable_conv.shape[0]

        img_FLS = np.pad(
            img_FLS,
            ((pad_h, pad_h), (pad_w, pad_w)),
            mode='constant',
            constant_values=moy
        )

        return img_FLS, H_init, W_init, pad_h, pad_w

    # ------------------------------------------------------------------ #
    # 2. template matching
    # ------------------------------------------------------------------ #

    def _template_match(self, img_FLS, cable_conv, H_init, W_init, pad_h, pad_w):

        img32  = img_FLS.astype(np.float32)
        kern32 = cable_conv.astype(np.float32)

        # c1 = cv2.filter2D(img32, -1, kern32,
        #                   borderType=cv2.BORDER_REPLICATE)
        # c2 = cv2.filter2D(img32, -1, np.flip(kern32).copy(),
        #                   borderType=cv2.BORDER_REPLICATE)

        # c = np.abs(c2 - c1)
        # c = c[pad_h:pad_h + H_init, pad_w:pad_w + W_init]
        kern_diff = np.flip(kern32).copy() - kern32
        c = np.abs(cv2.filter2D(img32, -1, kern_diff, borderType=cv2.BORDER_REPLICATE))
        c = c[pad_h:pad_h + H_init, pad_w:pad_w + W_init]

        return c

    # ------------------------------------------------------------------ #
    # 3. detection
    # ------------------------------------------------------------------ #

    def extract_detections(self, c, img_det_mask):

        val_quantile = float(self._dcfg.val_quantile)
        seuil_aires  = float(self._dcfg.seuil_aires)
        type_seuil   = str(self._dcfg.type_seuil)

        ind_non_vide = img_det_mask > 0

        if type_seuil == 'quantile' and np.any(ind_non_vide):
            seuil = float(np.quantile(c[ind_non_vide], val_quantile))
        else:
            seuil = float(val_quantile)

        imbincorr       = c > seuil
        imlabelcorr, _  = scipy.ndimage.label(imbincorr, structure=np.ones((3, 3)))

        aires = np.bincount(imlabelcorr.ravel())
        ind   = np.where(aires > seuil_aires)[0]
        ind   = ind[ind != 0]

        imbincorr2      = np.isin(imlabelcorr, ind)
        imlabelcorr2, _ = scipy.ndimage.label(imbincorr2, structure=np.ones((3, 3)))

        props = regionprops(imlabelcorr2)

        if len(props) == 0:
            return np.zeros((0, 2)), np.zeros((0, 4)), np.array([[0, 0]]), seuil

        bb2 = np.array([
            [p.bbox[1], p.bbox[0],
             p.bbox[3] - p.bbox[1],
             p.bbox[2] - p.bbox[0]]
            for p in props
        ], dtype=np.float32)

        cc2 = np.array([
            [p.centroid[1], p.centroid[0]]
            for p in props
        ], dtype=np.float32)

        max_val = np.max(c)
        C_maxi  = np.argwhere(c == max_val)

        return cc2, bb2, C_maxi, seuil

    # ------------------------------------------------------------------ #
    # 4. polar → cartesian inverse transform + crop correction
    # ------------------------------------------------------------------ #

    def _polar_to_cartesian(self, cc2_polar, apex_col, apex_row, dx,
                             r_max, theta_min, theta_max,
                             nr, ntheta, jmini, imini):

        r_axis     = np.linspace(0, r_max, nr)
        theta_axis = np.linspace(theta_min, theta_max, ntheta)

        cc2_cart = []
        for (col_p, row_p) in cc2_polar:
            r_m     = r_axis[int(np.clip(row_p, 0, nr - 1))]
            theta_d = theta_axis[int(np.clip(col_p, 0, ntheta - 1))]

            dc = (r_m / dx) * np.cos(np.radians(theta_d))  # cos
            dr = (r_m / dx) * np.sin(np.radians(theta_d))  # sin

            col_cart = apex_col + dc
            row_cart = apex_row + dr 
            cc2_cart.append([col_cart, row_cart])

        return np.array(cc2_cart, dtype=np.float32)