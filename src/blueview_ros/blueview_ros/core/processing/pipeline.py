# processing/pipeline.py
"""
processing/pipeline.py

polar → normalization → mosaic
call on main_offline.py / main_realtime.py 
"""

from sources.sonar_frame import FileInfo
from processing.normalization import Normalizer
from processing.mosaic import MosaicBuilder


class ProcessPipeline:
    """
    사용 예:
        pipeline = ProcessPipeline(cfg, normalizer, src)
        img_FLS_tout, img_FLS_mask_tout = pipeline.init_run(iping_deb, cap_ROV, info)
        img_mos, img_mask, img_FLS_tout, img_FLS_mask_tout, lims_mos, img_full_shape = pipeline.update(...)
    """

    def __init__(self, cfg, normalizer: Normalizer, src):
        self._cfg        = cfg
        self._normalizer = normalizer
        self._src        = src
        self._builder    = MosaicBuilder(cfg, normalizer, src)

    def init_run(self, iping_deb: int, cap_ROV, info: FileInfo):
        """첫 Nping_mos-1 핑 초기화
        MATLAB: mosaic_FLS_nav_init_function(...)

        Returns:
            img_FLS_tout, img_FLS_mask_tout
        """
        return self._builder.mosaic_FLS_nav_init_function(
            iping_deb, cap_ROV, info
        )

    def update(
        self,
        img_FLS_tout, img_FLS_mask_tout,
        iping_deb, iping_fin,
        depx_cum, depy_cum,
        cap_ROV, cap_cable, info: FileInfo,
    ):
        """모자이크 업데이트
        MATLAB: mosaic_FLS_nav_function(...)

        Returns:
            img_det_display  : 탐지용 모자이크 (opt_reduit 마스크 적용 후)
            img_det_mask     : 탐지용 마스크
            img_son_display  : 표시용 모자이크 (opt_reduit 마스크 적용 전)
            img_FLS_tout     : 업데이트된 핑 리스트
            img_FLS_mask_tout: 업데이트된 마스크 리스트
            lims_mos         : crop 좌표 [imini, imaxi, jmini, jmaxi]
            img_full_shape   : crop 전 이미지 크기 (H, W)
            apex_list        : apex 좌표 리스트
            apex_col_mean    : 평균 x 좌표
            apex_row_mean    : 평균 y 좌표
            img_before_crop  : crop 전 모자이크 이미지
            img_polar        : 폴라 변환 이미지
            img_polar_mask   : 폴라 마스크
            theta_min        : 최소 각도
            theta_max        : 최대 각도
            r_max            : 최대 거리
        """
        (
            img_det_display, img_det_mask, img_son_display,
            img_FLS_tout, img_FLS_mask_tout,
            lims_mos, img_full_shape,
            apex_list, apex_col_mean, apex_row_mean, img_before_crop,
            img_polar, img_polar_mask, theta_min, theta_max, r_max
        ) = self._builder.mosaic_FLS_nav_function(
                img_FLS_tout, img_FLS_mask_tout,
                iping_deb, iping_fin,
                depx_cum, depy_cum,
                cap_ROV, cap_cable, info
            )

        return (
            img_det_display, img_det_mask, img_son_display,
            img_FLS_tout, img_FLS_mask_tout,
            lims_mos, img_full_shape,
            apex_list, apex_col_mean, apex_row_mean, img_before_crop,
            img_polar, img_polar_mask, theta_min, theta_max, r_max
        )