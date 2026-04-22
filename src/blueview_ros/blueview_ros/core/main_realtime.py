# main_realtime.py

import numpy as np
from pathlib import Path
from utils.geo_converter import GeoConverter
from config import cfg_data
from processing.normalization import Normalizer
from processing.navigation import NavigationProcessor
from processing.pipeline import ProcessPipeline
from processing.mosaic import imrotate
from config import TemplateManager
from detection.cable_detector import CableDetector
from tracking.cable_tracker import CableTracker
from utils.profiler import PipelineProfiler


class RealtimePipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.normalizer = Normalizer(cfg)
        self.nav_proc   = NavigationProcessor(cfg)
        self.pipeline   = None
        self.tmpl_mgr   = TemplateManager(cfg)
        self.detector   = CableDetector(cfg, self.tmpl_mgr)
        self.tracker    = CableTracker(cfg)
        self.geo        = GeoConverter(cfg)
        self.Nping_mos         = int(self.cfg.mosaic.Nping_mos)
        self.flag_FLS_mos      = int(self.cfg.mosaic.flag_FLS_mos)
        self.flag_rotate_cable = int(self.cfg.mosaic.flag_rotate_cable)
        self.img_FLS_tout      = [None] * self.Nping_mos
        self.img_FLS_mask_tout = [None] * self.Nping_mos

        self.x_FLS_history   = []
        self.y_FLS_history   = []
        self.cap_ROV_history = []
        self.x_utm_detec = []
        self.y_utm_detec = []
        self.prev_ddmin = 0.0
        self.idetec     = 0
        self.iping      = 0

        # ── time checker ─────────────────────────────────────────────────
        self.profiler = PipelineProfiler()

    def _dist_min_max(self, info):
        mcfg = self.cfg.mosaic
        resol = info.dx if info.dx > 1e-6 else self.cfg.polar.resol
        
        dist_min_sonar = mcfg.dist_min_sonar
        dist_max_sonar = mcfg.dist_max_sonar

        dist_min_sonar_echant = int(np.floor(float(dist_min_sonar) / resol + 0.5))

        if str(dist_max_sonar).lower() in ('max', 'end') or int(dist_max_sonar) == -1:
            dist_max_sonar_echant = info.nbrange
        else:
            dist_max_sonar_echant = int(np.floor(float(dist_max_sonar) / resol + 0.5))

        return dist_min_sonar_echant, dist_max_sonar_echant

    def _preprocess_frame(self, frame, info, cap_ROV_val):
        from processing.polar import cree_eventail_fls_reg, cree_eventail_fls_irr

        img = frame.img.copy()
        
        # [Range Filter] dist_min_sonar, dist_max_sonar 
        dist_min_idx, dist_max_idx = self._dist_min_max(info)
        img[:dist_min_idx, :] = 0.0
        img[dist_max_idx :, :] = 0.0

        img = self.normalizer.type_converter(img)
        flag_norm = int(self.normalizer._ncfg.flag_norm_globale)
        if flag_norm == 1:
            img_pn = self.normalizer.shape_converter(self.normalizer._img_pournorm, img.shape)
            img    = self.normalizer.apply_normalization(img, img_pn)

        if not info.flag_theta_irregulier:
            img_pol = cree_eventail_fls_reg(img, info.theta_ouv, info.offset, info.dx)
        else:
            img_pol = cree_eventail_fls_irr(img, info.theta, info.offset, info.dx)

        H_orig, W_orig = img_pol.shape[:2]
        img_FLS_tmp  = np.vstack([img_pol, np.zeros_like(img_pol)])
        sonar_center = (W_orig / 2.0, float(H_orig - 1))

        delta_cap_FLS = float(self.cfg.navigation.delta_cap_FLS)
        angle = -float(cap_ROV_val) + delta_cap_FLS

        img_FLS      = imrotate(img_FLS_tmp, angle, center=sonar_center)
        img_FLS_mask = (img_FLS > 0).astype(np.float32)

        return img_FLS, img_FLS_mask

    def process_ping(self, info, frame, nav_data):

        # ── Pipeline init ───────────────────────────────────────
        if self.pipeline is None:
            class MockSrc:
                def __init__(self, info):
                    self.info = info
            self.pipeline = ProcessPipeline(self.cfg, self.normalizer, MockSrc(info))

        # ── nav data ────────────────────────────────────────────────
        lat_ROV_val = np.array([float(nav_data['lat_ROV'])])
        lon_ROV_val = np.array([float(nav_data['lon_ROV'])])
        cap_ROV_val = float(nav_data['cap_ROV'])

        x_ROV, y_ROV = self.geo.ll2utm(lat_ROV_val, lon_ROV_val)
        x_FLS_val, y_FLS_val = self.nav_proc._lever_arm(x_ROV, y_ROV, np.array([cap_ROV_val]))

        curr_x_FLS = float(x_FLS_val[0])
        curr_y_FLS = float(y_FLS_val[0])

        self.x_FLS_history.append(curr_x_FLS)
        self.y_FLS_history.append(curr_y_FLS)
        self.cap_ROV_history.append(cap_ROV_val)

        # ── [1] PREPROCESS ─────────────────────────────────────────────
        self.profiler.start('total')
        self.profiler.start('preprocess')

        img_FLS, img_FLS_mask = self._preprocess_frame(frame, info, cap_ROV_val)

        self.profiler.end('preprocess')

        # sliding window
        for iii in range(self.Nping_mos - 1):
            self.img_FLS_tout[iii]      = self.img_FLS_tout[iii + 1]
            self.img_FLS_mask_tout[iii] = self.img_FLS_mask_tout[iii + 1]
        self.img_FLS_tout[-1]      = img_FLS
        self.img_FLS_mask_tout[-1] = img_FLS_mask

        # fill buffer
        if self.iping < self.Nping_mos - 1:
            self.iping += 1
            return None

        self.idetec += 1

        # ── depx_cum ───────────────────────────────────────────────────
        dx_val = info.dx if info.dx > 1e-6 else self.cfg.polar.resol
        dy_val = info.dy if info.dy > 1e-6 else self.cfg.polar.resol

        hist_x   = np.array(self.x_FLS_history[-self.Nping_mos:])
        hist_y   = np.array(self.y_FLS_history[-self.Nping_mos:])
        hist_cap = np.array(self.cap_ROV_history[-self.Nping_mos:])
        ddx          = np.concatenate([[0.0], np.diff(hist_x)])
        ddy          = np.concatenate([[0.0], np.diff(hist_y)])
        depx_cum_seg = np.cumsum(ddx) / dx_val
        depy_cum_seg = np.cumsum(ddy) / dy_val
        cap_ROV_seg  = hist_cap
        cap_cable    = self.nav_proc._cap_cable(np.array(self.cfg.navigation.latlonCable))

        # ── [2] MOSAIC ─────────────────────────────────────────────────
        self.profiler.start('mosaic')

        (img_det_display, img_det_mask, img_son_display,
         self.img_FLS_tout, self.img_FLS_mask_tout,
         lims_mos, img_full_shape,
         apex_list, apex_col_mean, apex_row_mean, img_before_crop) = self.pipeline.update(
            self.img_FLS_tout, self.img_FLS_mask_tout,
            0, self.Nping_mos - 1,
            depx_cum_seg, depy_cum_seg,
            cap_ROV_seg, cap_cable, info
        )

        self.profiler.end('mosaic')
        print(f"[debug] img_det_mask nonzero={np.count_nonzero(img_det_mask)}, img shape={img_det_display.shape}")

        # ── [3] DETECT ─────────────────────────────────────────────────
        self.profiler.start('detect')

        cc2, bb2, C_maxi, c, seuil = self.detector.detect(img_det_display, img_det_mask)

        self.profiler.end('detect')

        # ── reverse rotate ────────────────────────────────────────────────────
        if self.flag_rotate_cable == 1:
            c_geo, det_mask_geo, son_geo, det_geo, lims_mos = self.geo.reverse_rotate_to_geo(
                lims_mos, img_full_shape, c, img_det_mask, img_son_display, img_det_display, cap_cable
            )
            cc2, bb2, C_maxi, _ = self.detector.extract_detections(c_geo, det_mask_geo)
            img_son_display = son_geo
            img_det_display = det_geo
            c = c_geo

        # ── georeferencing ───────────────────────────────────────────────
        x_ref_window = np.array(self.x_FLS_history[-self.Nping_mos:])
        y_ref_window = np.array(self.y_FLS_history[-self.Nping_mos:])

        x_utm_img, y_utm_img = self.geo.get_utm_img(
            lims_mos, img_full_shape, 0, x_ref_window, y_ref_window, info.dx
        )

        p = self.nav_proc._cable_polyfit(np.array(self.cfg.navigation.latlonCable))
        x_utm_cable, y_utm_cable = self.nav_proc._cable_utm(
            np.array([curr_x_FLS]), np.array([curr_y_FLS]), p, info.dx
        )

        _, x_cable_img, y_cable_img = self.geo.get_cable_img(
            x_utm_cable, y_utm_cable, x_utm_img, y_utm_img
        )

        # ── [4] TRACK ─────────────────────────────────────────────────
        self.profiler.start('track')

        ddmin_res, _, iddmin, delta_y_cable = self.nav_proc._cable_sonar_distance(
            np.array([curr_x_FLS]), np.array([curr_y_FLS]), x_utm_cable, y_utm_cable
        )

        curr_ddmin       = float(ddmin_res[0])
        diff_ddmin       = curr_ddmin - self.prev_ddmin if self.iping >= self.Nping_mos else 0.0
        dep_th_mod_iping = float(self.nav_proc._dep_th_mod(iddmin, delta_y_cable, 1)[0])

        result_tracker = self.tracker.update(
            cc2, bb2, self.iping,
            diff_ddmin  = diff_ddmin,
            ddmin       = curr_ddmin,
            dep_th_mod  = dep_th_mod_iping,
            dx          = info.dx,
            y_utm_img   = y_utm_img,
            y_cable_img = y_cable_img,
        )

        self.profiler.end('track')
        self.profiler.end('total')

        # ── profiler commit ────────────────────────────────────────────
        self.profiler.commit(self.iping)

        # 10 ping per report
        if self.iping % 10 == 0:
            self.profiler.report()

        # ── rest of logic ───────────────────────────────────────────
        self.prev_ddmin = curr_ddmin
        self.iping     += 1

        self.x_FLS_history.pop(0)
        self.y_FLS_history.pop(0)
        self.cap_ROV_history.pop(0)

        # ── KML accumulation + lat/lon conversion ────────────────────────────────────
        lat_detec = 0.0
        lon_detec = 0.0
        Centre_encours = result_tracker.temp
        if result_tracker.flag_OK == 1 and isinstance(Centre_encours, np.ndarray) and Centre_encours.ndim == 2:
            for ii in range(len(Centre_encours)):
                x_enc = float(Centre_encours[ii, 0]) * info.dx
                y_enc = float(Centre_encours[ii, 1]) * info.dx
                self.x_utm_detec.append(x_enc + float(x_utm_img[0]))
                self.y_utm_detec.append(-y_enc + float(y_utm_img[-1]))
            # last detected point lat/lon conversion
            lats_pt, lons_pt = self.geo.utm2ll(
                np.array([self.x_utm_detec[-1]]),
                np.array([self.y_utm_detec[-1]])
            )
            lat_detec = float(lats_pt[0])
            lon_detec = float(lons_pt[0])

        return {
            'img_son_display': img_son_display,
            'img_det_display': img_det_display,
            'cc2'            : cc2,
            'bb2'            : bb2,
            'tracked'        : result_tracker.temp,
            'flag_OK'        : result_tracker.flag_OK,
            'iping'          : self.iping - 1,
            'idetec'         : self.idetec,
            'ddmin'          : curr_ddmin,
            'diff_ddmin'     : diff_ddmin,
            'x_cable_img'    : x_cable_img,
            'y_cable_img'    : y_cable_img,
            'x_utm_img'      : x_utm_img,
            'y_utm_img'      : y_utm_img,
            'x_fls'          : curr_x_FLS,
            'y_fls'          : curr_y_FLS,
            'yaw_fls'        : cap_ROV_val,
            'dx'             : info.dx,
            'lat_cable'      : lat_detec,   # detected cable latitude (valid only when flag_OK==1)
            'lon_cable'      : lon_detec,   # detected cable longitude (valid only when flag_OK==1)
        }

    def save_kml(self, path: str):
        if len(self.x_utm_detec) == 0:
            print("[KML] No detections to save.")
            return
        x_arr = np.array(self.x_utm_detec)
        y_arr = np.array(self.y_utm_detec)
        lats, lons = self.geo.utm2ll(x_arr, y_arr)
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<kml xmlns="http://www.opengis.net/kml/2.2">\n<Document>\n')
            for i, (lat, lon) in enumerate(zip(lats, lons)):
                f.write(f'  <Placemark><name>{i}</name>')
                f.write(f'<Point><coordinates>{float(lon):.8f},{float(lat):.8f},0</coordinates></Point>')
                f.write('</Placemark>\n')
            f.write('</Document>\n</kml>\n')
        print(f"[KML] {len(lats)} detections → {path}")

    def save_profile(self, path: str = '/tmp/pipeline_profile.csv'):
        """CSV 저장 + 터미널 최종 리포트"""
        self.profiler.report()
        self.profiler.save_csv(path)