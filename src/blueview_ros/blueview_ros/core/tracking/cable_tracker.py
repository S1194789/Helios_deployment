# tracking/cable_tracker.py

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class TrackerResult:
    temp:    object
    iping:   int
    flag_OK: int
    bbox:    object


class CableTracker:

    def __init__(self, cfg):
        self._tcfg = cfg.tracking
        self.flag_detec_filtre_init = 0
        self.pos_encours = np.array([1.0])
        self._prev_result: Optional[TrackerResult] = None
        self.fail_count = 0  # fail count
        self.flag_detec_mat = [[0, 0]]

    # ---------------------- MAIN ---------------------- #
    def update(
        self,
        cc2,
        bb2,
        iping,
        diff_ddmin,
        ddmin,
        dep_th_mod,
        dx,
        y_utm_img,
        y_cable_img,
    ):

        delta_err         = float(self._tcfg.delta_err)
        seuil_y_detec     = float(self._tcfg.seuil_y_detec)
        seuil_y_fin_detec = float(self._tcfg.seuil_y_fin_detec)

        if diff_ddmin < 0 and ddmin >= seuil_y_fin_detec:

            if self.flag_detec_filtre_init == 0:
                result = self._first_detection(
                    cc2, bb2, iping,
                    seuil_y_detec, dx, y_utm_img, y_cable_img
                )
            else:
                result = self._track(
                    cc2, bb2, iping, dep_th_mod, delta_err
                )

        else:
            self.flag_detec_mat.append([iping, -1])
            self.flag_detec_filtre_init = 0
            result = TrackerResult(temp=None, iping=iping, flag_OK=-1, bbox=None)

        if result.flag_OK == 1:
            self._prev_result = result
            self.fail_count = 0  # [Fix] reset fail count
        else:
            # [Fix] reset fail count
            if self.fail_count >= 3:
                print(f"[Tracker] Lost cable for {self.fail_count} pings. Resetting for re-init.")
                self.flag_detec_filtre_init = 0
                self.fail_count = 0 
        # [Fix] reset fail count
        if len(self.pos_encours) == 1:
            self.flag_detec_filtre_init = 0

        return result

    # ---------------------- FIRST DETECTION ---------------------- #
    def _first_detection(
        self,
        cc2,
        bb2,
        iping,
        seuil_y_detec,
        dx,
        y_utm_img,
        y_cable_img,
    ):

        self.flag_detec_mat.append([iping, 0])

        if len(cc2) == 0 or len(y_cable_img) == 0:
            return TrackerResult(temp=np.zeros((0, 2)), iping=iping, flag_OK=0, bbox=np.zeros((0, 4)))
        # y detect : distance from the bottom of the image
        y_detec = (len(y_utm_img) - (cc2[:, 1] + 1)) * dx

        Y_cable2, Y_detec_mat = np.meshgrid(y_cable_img, y_detec)
        diff_ord = np.abs(Y_cable2 - Y_detec_mat)
        
        min_diff = float(np.min(diff_ord))
        # if the difference is less than this value, it is judged that the detected object and the cable are close to each other.
        if min_diff <= seuil_y_detec:

            self.flag_detec_filtre_init = 1
            # indagarder1 is the index of the detected object
            indagarder1, _ = np.where(diff_ord <= seuil_y_detec)

            # remove duplicate index
            indagarder = np.unique(indagarder1)
            # get the index of the detected object
            temp = cc2[indagarder, :]
            flag_OK = 1

            self.pos_encours = temp[:, 1].copy()

            if len(bb2) > 0 and len(indagarder) > 0:
                bbox = bb2[indagarder, :]
            else:
                bbox = np.zeros((0, 4))

            return TrackerResult(temp=temp, iping=iping, flag_OK=flag_OK, bbox=bbox)

        else:
            return TrackerResult(temp=np.zeros((0, 2)), iping=iping, flag_OK=0, bbox=np.zeros((0, 4)))

    # ---------------------- TRACK ---------------------- #
    def _track(
        self,
        cc2,
        bb2,
        iping,
        dep_th_mod,
        delta_err,
    ):

        self.flag_detec_mat.append([iping, 1])
        if len(cc2) == 0:
            temp = self._prev_result.temp if self._prev_result else np.zeros((0, 2))
            bbox = self._prev_result.bbox if self._prev_result else np.zeros((0, 4))
            flag_OK = 0
            if isinstance(temp, np.ndarray):
                self.pos_encours = temp[:, 1].copy()
            return TrackerResult(temp=temp, iping=iping, flag_OK=flag_OK, bbox=bbox)

        # ---------------- MATRIX ---------------- #
        diff_mat = cc2[:, 1:2] - self.pos_encours[np.newaxis, :]

        if dep_th_mod >= 0:
            mask = (diff_mat >= -delta_err) & (diff_mat <= (delta_err + dep_th_mod))
        else:
            mask = (diff_mat >= (-delta_err + dep_th_mod)) & (diff_mat <= delta_err)

        ind_row, ind_col = np.where(mask)

        # 
        if len(ind_row) == 0:
            indagarder = np.array([], dtype=int)
        else:
            indagarder = np.unique(ind_row)

        # ---------------- RESULT ---------------- #
        if len(indagarder) == 0:
            temp = self._prev_result.temp if self._prev_result else np.zeros((0, 2))
            bbox = self._prev_result.bbox if self._prev_result else np.zeros((0, 4))
            flag_OK = 0
            # [Fix] update the pos_encours
            if isinstance(self.pos_encours, np.ndarray):
                self.pos_encours += dep_th_mod
        else:
            temp = cc2[indagarder, :]
            flag_OK = 1
            if len(bb2) > 0:
                bbox = bb2[indagarder, :]
            else:
                bbox = np.zeros((0, 4))

        if isinstance(temp, np.ndarray) and temp.ndim == 2:
            self.pos_encours = temp[:, 1].copy()

        return TrackerResult(temp=temp, iping=iping, flag_OK=flag_OK, bbox=bbox)
