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
        self.fail_count = 0  # 임의 : 추적 실패 횟수 카운터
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
            self.fail_count = 0  # 임의 : 성공 시 카운터 초기화
        else:
            # 임의 : 일정 횟수 이상 실패하면 리셋하여 다시 _first_detection 시도
            if self.fail_count >= 3:
                print(f"[Tracker] Lost cable for {self.fail_count} pings. Resetting for re-init.")
                self.flag_detec_filtre_init = 0
                self.fail_count = 0 # 여기까지 임의 

        # [Fix] 검출된 점이 1개뿐이면 선을 긋기 부족하므로 다시 탐지하도록 초기화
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
        # 객체가 이미지 하단에서 y_detec미터 떨어져 있다는 의미
        y_detec = (len(y_utm_img) - (cc2[:, 1] + 1)) * dx

        Y_cable2, Y_detec_mat = np.meshgrid(y_cable_img, y_detec)
        diff_ord = np.abs(Y_cable2 - Y_detec_mat)
        #차이 값이 작을수록 탐지된 객체와 케이블이 유사하다고 판단할 수 있습니다.
        min_diff = float(np.min(diff_ord))
#이 값 이하의 차이는 탐지된 객체와 케이블이 근접해 있다는 판단을 내리는 기준입니다.
        if min_diff <= seuil_y_detec:

            self.flag_detec_filtre_init = 1
#indagarder1**는 탐지된 객체들의 유효한 인덱스를 나타냅니다
            indagarder1, _ = np.where(diff_ord <= seuil_y_detec)

            # 유효한 인덱스(indagarder1)를 오름차순으로 정렬합니다.
            # 중복 제거 (np.unique로 최적화)
            indagarder = np.unique(indagarder1)
        #indagarder**에서 선택된 인덱스에 해당하는 **cc2**의 값을 가져옵니다.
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
#cc2의 길이가 0이라면, 탐지된 객체가 없다는 뜻
        if len(cc2) == 0:
            #이전의 추적 위치(즉, self._prev_result.temp)를 가져옵니다
            temp = self._prev_result.temp if self._prev_result else np.zeros((0, 2))
            bbox = self._prev_result.bbox if self._prev_result else np.zeros((0, 4))
            flag_OK = 0
            #객체가 추적되지 않았을 때, **flag_OK**를 0으로 설정 추적실패
            #temp가 np.ndarray (NumPy 배열)인지 확인합니다. temp가 유효한 위치 배열일 경우,
            #  **self.pos_encours**를 업데이트합니다.
            if isinstance(temp, np.ndarray):
                self.pos_encours = temp[:, 1].copy()
            return TrackerResult(temp=temp, iping=iping, flag_OK=flag_OK, bbox=bbox)

        # ---------------- MATRIX ---------------- #
        # MATLAB의 repmat(np.tile)을 브로드캐스팅(Broadcasting)으로 최적화하여 메모리 할당 제거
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
            # [Fix] 임의 ; 탐지 실패하더라도 로봇의 이동량만큼 예측 위치를 강제로 업데이트
            # 임의 : 이렇게 해야 추적 윈도우가 "고정된 픽셀"에 갇히지 않고 케이블을 따라감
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
