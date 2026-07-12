# processing/pipeline.py

from blueview_ros.core.sources.sonar_frame import FileInfo
from blueview_ros.core.processing.normalization import Normalizer
from blueview_ros.core.processing.mosaic import MosaicBuilder


class ProcessPipeline:

    def __init__(self, cfg, normalizer: Normalizer, src):
        self._cfg        = cfg
        self._normalizer = normalizer
        self._src        = src
        self._builder    = MosaicBuilder(cfg, normalizer, src)

    def init_run(self, iping_deb: int, cap_ROV, info: FileInfo):
        # Initialize mosaic
        return self._builder.mosaic_FLS_nav_init_function(
            iping_deb, cap_ROV, info
        )

    def update(
        self,
        img_FLS_tout, img_FLS_mask_tout,
        iping_deb, iping_fin,
        depx_cum, depy_cum,
        cap_ROV, cap_cable, info: FileInfo,
        cap_ROV_per_ping=None,
    ):
        """mosaic update
        MATLAB: mosaic_FLS_nav_function(...)

        Returns:
            img_det_display  : Detection mosaic (with opt_reduit mask applied)
            img_det_mask     : Detection mask
            img_son_display  : Visual display mosaic (before opt_reduit mask)
            img_FLS_tout     : Updated list of pings
            img_FLS_mask_tout: Updated list of masks
            lims_mos         : Crop boundaries [imini, imaxi, jmini, jmaxi]
            img_full_shape   : Image size before cropping (H, W)
            apex_list        : List of sonar apex coordinates
            apex_col_mean    : Mean x coordinate of apex
            apex_row_mean    : Mean y coordinate of apex
            img_before_crop  : Mosaic image before crop
            img_polar        : Polar transformed image
            img_polar_mask   : Polar mask
            theta_min        : Minimum angle
            theta_max        : Maximum angle
            r_max            : Maximum range
        """
        # Update mosaic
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
                cap_ROV, cap_cable, info,
                cap_ROV_per_ping=cap_ROV_per_ping
            )

        return (
            img_det_display, img_det_mask, img_son_display,
            img_FLS_tout, img_FLS_mask_tout,
            lims_mos, img_full_shape,
            apex_list, apex_col_mean, apex_row_mean, img_before_crop,
            img_polar, img_polar_mask, theta_min, theta_max, r_max
        )