# detection/cable_detector.py

import numpy as np
import cv2
import scipy.ndimage
from skimage.measure import regionprops


class CableDetector:

    def __init__(self, cfg, template_manager):
        self._dcfg     = cfg.detection
        self._template = template_manager
        self.last_contours = []

        raw_cable = template_manager.cable_conv

        # Check if we should rotate the template (flag_rotate_template is 1)
        flag_rotate_template = int(self._dcfg.get('flag_rotate_template', 0))
        if flag_rotate_template == 1:
            from blueview_ros.core.processing.navigation import NavigationProcessor
            nav_proc = NavigationProcessor(cfg)
            cap_cable = nav_proc._cap_cable(np.array(cfg.navigation.latlonCable))

            angle = -90.0 + cap_cable

            h, w = raw_cable.shape
            max_dim = max(h, w)
            mean_val = np.mean(raw_cable)
            square_canvas = np.full((max_dim, max_dim), mean_val, dtype=np.float32)

            y_offset = (max_dim - h) // 2
            x_offset = (max_dim - w) // 2
            square_canvas[y_offset : y_offset + h, x_offset : x_offset + w] = raw_cable

            center = (max_dim / 2.0, max_dim / 2.0)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated_canvas = cv2.warpAffine(square_canvas, M, (max_dim, max_dim), borderMode=cv2.BORDER_REPLICATE)

            # Crop to the active rotated template bounding box
            diff = np.abs(rotated_canvas - mean_val)
            non_zero_coords = np.argwhere(diff > 1e-3)
            if len(non_zero_coords) > 0:
                y_min, x_min = non_zero_coords.min(axis=0)
                y_max, x_max = non_zero_coords.max(axis=0) + 1
                margin = 5
                y_min = max(0, y_min - margin)
                x_min = max(0, x_min - margin)
                y_max = min(max_dim, y_max + margin)
                x_max = min(max_dim, x_max + margin)
                self.cable_conv = rotated_canvas[y_min:y_max, x_min:x_max]
            else:
                self.cable_conv = rotated_canvas
            print(f"[CableDetector] Rotated template by {angle:.2f} deg to match cable heading {cap_cable:.2f} deg. New shape: {self.cable_conv.shape}")
        else:
            self.cable_conv = raw_cable
            print(f"[CableDetector] Template loaded without rotation. Shape: {self.cable_conv.shape}")

    # --- Main Pipeline ---

    def detect(self, img_det_display: np.ndarray, img_det_mask: np.ndarray,
               is_polar: bool = False,
               apex_col: float = 0.0, apex_row: float = 0.0,
               dx: float = 0.0, r_max: float = 0.0,
               theta_min: float = 0.0, theta_max: float = 0.0,
               jmini: float = 0.0, imini: float = 0.0,
               nr: int = 1000, ntheta: int = 1000):

        cable_conv = self.cable_conv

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

    # --- 1. Fill and pad image to avoid edge artifacts ---

    def _fill_and_pad(self, img_FLS, img_det_mask, cable_conv):
        H_init, W_init = img_FLS.shape

        pad_w = cable_conv.shape[1]
        pad_h = max(150, cable_conv.shape[0])

        mask_positive = img_det_mask > 0
        if np.any(mask_positive):
            moy = float(np.mean(img_FLS[mask_positive]))
        else:
            moy = 0.0

        # Allocate padded image array with mean background value
        img_FLS_padded = np.full(
            (H_init + 2 * pad_h, W_init + 2 * pad_w),
            moy,
            dtype=np.float32
        )

        # Copy image to center of padded array
        center_view = img_FLS_padded[pad_h : pad_h + H_init, pad_w : pad_w + W_init]
        np.copyto(center_view, img_FLS, where=mask_positive)

        img_FLS = img_FLS_padded

        return img_FLS, H_init, W_init, pad_h, pad_w

    # --- 2. Template matching ---

    def _template_match(self, img_FLS, cable_conv, H_init, W_init, pad_h, pad_w):
        # Zero-mean template filtering
        kern_diff = (cable_conv - np.mean(cable_conv)).astype(np.float32)
        kh, kw = kern_diff.shape
        
        # Use cv2.matchTemplate (much faster than cv2.filter2D for large templates)
        c_match = cv2.matchTemplate(img_FLS.astype(np.float32), kern_diff, cv2.TM_CCORR)
        c = np.abs(c_match)
        
        # Align crop index: crop index for filter2D was pad_h, corresponding index for matchTemplate is pad_h - kh // 2
        start_h = pad_h - kh // 2
        start_w = pad_w - kw // 2
        c = c[start_h : start_h + H_init, start_w : start_w + W_init]

        return c

    # --- 3. Blob extraction ---

    def extract_detections(self, c, img_det_mask):
        val_quantile = float(self._dcfg.val_quantile)
        seuil_aires  = float(self._dcfg.seuil_aires)
        type_seuil   = str(self._dcfg.type_seuil)

        ind_non_vide = img_det_mask > 0

        if type_seuil == 'quantile' and np.any(ind_non_vide):
            seuil = float(np.quantile(c[ind_non_vide], val_quantile))
        else:
            seuil = float(val_quantile)

        imbincorr = c > seuil

        # Connected components analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            imbincorr.astype(np.uint8), connectivity=8
        )

        max_val = np.max(c)
        C_maxi  = np.argwhere(c == max_val)

        if num_labels <= 1:
            self.last_contours = []
            return np.zeros((0, 2)), np.zeros((0, 4)), C_maxi, seuil

        # Filter by area size
        valid_indices = np.where(stats[1:, cv2.CC_STAT_AREA] > seuil_aires)[0] + 1

        if len(valid_indices) == 0:
            self.last_contours = []
            return np.zeros((0, 2)), np.zeros((0, 4)), C_maxi, seuil

        # Get bounding boxes and centroids
        bb2 = stats[valid_indices, :4].astype(np.float32)
        cc2 = centroids[valid_indices].astype(np.float32)

        # Get contours corresponding to the valid connected components
        valid_mask = np.isin(labels, valid_indices).astype(np.uint8)
        contours, _ = cv2.findContours(valid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.last_contours = contours

        return cc2, bb2, C_maxi, seuil

    # --- 4. Polar to Cartesian transformation ---

    def _polar_to_cartesian(self, cc2_polar, apex_col, apex_row, dx,
                             r_max, theta_min, theta_max,
                             nr, ntheta, jmini, imini):

        r_axis     = np.linspace(0, r_max, nr)
        theta_axis = np.linspace(theta_min, theta_max, ntheta)

        cc2_cart = []
        for (col_p, row_p) in cc2_polar:
            r_m     = r_axis[int(np.clip(row_p, 0, nr - 1))]
            theta_d = theta_axis[int(np.clip(col_p, 0, ntheta - 1))]

            dc = (r_m / dx) * np.cos(np.radians(theta_d))
            dr = (r_m / dx) * np.sin(np.radians(theta_d))

            col_cart = apex_col + dc
            row_cart = apex_row + dr 
            cc2_cart.append([col_cart, row_cart])

        return np.array(cc2_cart, dtype=np.float32)