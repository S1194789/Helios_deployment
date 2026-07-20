# main_realtime.py
"""
main_realtime.py — Profiler Integrated Version

Changes:
  - Added utils.profiler.PipelineProfiler
  - Inserted start/end/commit timing for each stage of process_ping()
  - Removed old time.time() print lines
"""

import sys
from pathlib import Path

# Add package directories to sys.path to support standalone execution
core_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(core_dir))
sys.path.insert(0, str(core_dir.parent.parent))

import numpy as np
import cv2
from blueview_ros.core.utils.geo_converter import GeoConverter
from blueview_ros.core.config import cfg_data, TemplateManager
from blueview_ros.core.processing.normalization import Normalizer
from blueview_ros.core.processing.navigation import NavigationProcessor
from blueview_ros.core.processing.pipeline import ProcessPipeline
from blueview_ros.core.processing.mosaic import imrotate
from blueview_ros.core.detection.cable_detector import CableDetector
from blueview_ros.core.tracking.cable_tracker import CableTracker
from blueview_ros.core.tracking.interval_tracker import IntervalTrackerOnline, world_box_to_fls
from blueview_ros.core.visualization.sonar_viewer import get_ancestor_key
from collections import defaultdict
from blueview_ros.core.utils.profiler import PipelineProfiler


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
        self.flag_display_rotated = bool(self.cfg.mosaic.get('flag_display_rotated', False))
        self.img_FLS_tout      = [None] * self.Nping_mos
        self.img_FLS_mask_tout = [None] * self.Nping_mos

        self.x_FLS_history   = []
        self.y_FLS_history   = []
        self.cap_ROV_history = []
        self.det_on_history  = []
        self.prev_ddmin = 0.0
        self.idetec     = 0
        self.iping      = 0

        self.flag_interval = int(self.cfg.tracking.get('interval', 0))
        # Always initialize IntervalTrackerOnline to calculate det_on / det_off for both tracking modes
        self.interval_tracker = IntervalTrackerOnline(cfg)

        self.x_FLS_full_history = []
        self.y_FLS_full_history = []
        self.x_utm_detec = []
        self.y_utm_detec = []

        # Start timing
        self.profiler = PipelineProfiler()

        # Print active tracker mode
        if self.flag_interval == 1:
            print("\n>>> [Tracker Mode] ACTIVE: Interval Tracker <<<\n")
        else:
            print("\n>>> [Tracker Mode] ACTIVE: Kalman Filter Tracker <<<\n")
        import sys
        sys.stdout.flush()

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
        from blueview_ros.core.processing.polar import cree_eventail_fls_reg, cree_eventail_fls_irr

        img = frame.img.copy()
        
        
        dist_min_idx, dist_max_idx = self._dist_min_max(info)
        img[:dist_min_idx, :] = 0.0
        img[dist_max_idx :, :] = 0.0

        img = self.normalizer.type_converter(img)
        flag_norm = int(self.normalizer._ncfg.flag_norm_globale)
        if flag_norm == 1:
            img_pn = self.normalizer.shape_converter(self.normalizer._img_pournorm, img.shape)
            img    = self.normalizer.apply_normalization(img, img_pn)
        elif flag_norm == 2:
            img    = self.normalizer.apply_online_normalization(img)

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

        # Init pipeline
        if self.pipeline is None:
            class MockSrc:
                def __init__(self, info):
                    self.info = info
            self.pipeline = ProcessPipeline(self.cfg, self.normalizer, MockSrc(info))

        # Navigation update
        lat_ROV_val = np.array([float(nav_data['lat_ROV'])])
        lon_ROV_val = np.array([float(nav_data['lon_ROV'])])
        cap_ROV_val = float(nav_data['cap_ROV'])

        x_ROV, y_ROV = self.geo.ll2utm(lat_ROV_val, lon_ROV_val)
        x_FLS_val, y_FLS_val = self.nav_proc._lever_arm(x_ROV, y_ROV, np.array([cap_ROV_val]))

        curr_x_FLS = float(x_FLS_val[0])
        curr_y_FLS = float(y_FLS_val[0])
        cap_cable    = self.nav_proc._cap_cable(np.array(self.cfg.navigation.latlonCable))

        # Check det_on (always calculated using interval prior/FOV envelope to support bypass)
        if not self.interval_tracker.prior_initialized:
            self.interval_tracker.first_x_FLS = curr_x_FLS
            self.interval_tracker.first_y_FLS = curr_y_FLS
            self.interval_tracker.init_prior(curr_x_FLS, curr_y_FLS, self.geo, self.nav_proc)

        x_local = curr_x_FLS - self.interval_tracker.first_x_FLS
        y_local = curr_y_FLS - self.interval_tracker.first_y_FLS

        delta_cap_FLS = float(self.cfg.navigation.delta_cap_FLS)
        if self.flag_rotate_cable == 1:
            psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
            psi_cur_unrot = psi_cur - np.deg2rad(-90.0 + cap_cable)
            cable_prior_fls_unrot = world_box_to_fls(self.interval_tracker.cable_prior, x_local, y_local, psi_cur_unrot)
            det_on = not (cable_prior_fls_unrot & self.interval_tracker.fov_box).is_empty()
        else:
            psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))
            cable_prior_fls = world_box_to_fls(self.interval_tracker.cable_prior, x_local, y_local, psi_cur)
            det_on = not (cable_prior_fls & self.interval_tracker.fov_box).is_empty()

        # 1. Update GPS history (always done)
        self.x_FLS_history.append(curr_x_FLS)
        self.y_FLS_history.append(curr_y_FLS)
        self.x_FLS_full_history.append(curr_x_FLS)
        self.y_FLS_full_history.append(curr_y_FLS)
        self.cap_ROV_history.append(cap_ROV_val)
        self.det_on_history.append(det_on)

        # 2. Run preprocessing to keep FLS image buffers updated (always done, only ~30ms)
        self.profiler.start('total')
        self.profiler.start('preprocess')
        img_FLS, img_FLS_mask = self._preprocess_frame(frame, info, cap_ROV_val)
        self.profiler.end('preprocess')

        # 3. Shift coordinates (always done)
        for iii in range(self.Nping_mos - 1):
            self.img_FLS_tout[iii]      = self.img_FLS_tout[iii + 1]
            self.img_FLS_mask_tout[iii] = self.img_FLS_mask_tout[iii + 1]
        self.img_FLS_tout[-1]      = img_FLS
        self.img_FLS_mask_tout[-1] = img_FLS_mask

        # 4. Fill buffers check
        is_filling = (self.iping < self.Nping_mos - 1)
        self.iping += 1

        if is_filling:
            # If the sliding window is not yet full (startup phase), return None
            return None

        # 5. Maintain sliding navigation histories size
        if len(self.x_FLS_history) > self.Nping_mos:
            self.x_FLS_history.pop(0)
            self.y_FLS_history.pop(0)
            self.cap_ROV_history.pop(0)
            self.det_on_history.pop(0)

        # 6. Smart bypass if outside cable zone
        any_det_on = det_on or any(self.det_on_history)
        if not any_det_on:
            # Generate lightweight response for visualization when det_on is False
            dummy_img = np.zeros((100, 100), dtype=np.uint8)

            # Calculate distance to cable
            p = self.nav_proc._cable_polyfit(np.array(self.cfg.navigation.latlonCable))
            x_utm_cable, y_utm_cable = self.nav_proc._cable_utm(
                np.array([curr_x_FLS - 50.0, curr_x_FLS + 50.0]),
                np.array([curr_y_FLS - 50.0, curr_y_FLS + 50.0]),
                p, info.dx
            )
            ddmin_res, _, _, _ = self.nav_proc._cable_sonar_distance(
                np.array([curr_x_FLS]), np.array([curr_y_FLS]), x_utm_cable, y_utm_cable
            )
            curr_ddmin = float(ddmin_res[0])

            # Update tracker in frozen/idle state
            self.profiler.start('track')
            if self.flag_interval == 1:
                self.interval_tracker.update(
                    self.iping - 1, curr_x_FLS, curr_y_FLS, psi_cur,
                    dummy_img, dummy_img, dummy_img, 0.0, self.detector, info, self.geo, self.nav_proc,
                    0.0, 0.0
                )
            self.profiler.end('track')
            self.profiler.end('total')
            self.profiler.commit(self.iping - 1)

            # Handle DET OFF logging transition
            if self.interval_tracker.det_active_prev:
                num_frozen = len(self.interval_tracker.tracks) if self.flag_interval == 1 else 0
                print(f"   >>> [DET OFF] Sonar detection inactive: {num_frozen} tracks frozen")
                self.interval_tracker.det_active_prev = False

            return {
                'img_son_display': dummy_img,
                'img_det_display': dummy_img,
                'cc2'            : np.zeros((0, 2)),
                'bb2'            : np.zeros((0, 4)),
                'tracked'        : np.zeros((0, 2)),
                'flag_OK'        : -1, # DET OFF flag
                'iping'          : self.iping - 1,
                'idetec'         : self.idetec,
                'ddmin'          : curr_ddmin,
                'diff_ddmin'     : 0.0,
                'x_cable_img'    : np.array([]),
                'y_cable_img'    : np.array([]),
                'x_utm_img'      : np.array([curr_x_FLS]),
                'y_utm_img'      : np.array([curr_y_FLS]),
                'x_fls'          : curr_x_FLS,
                'y_fls'          : curr_y_FLS,
                'yaw_fls'        : cap_ROV_val,
                'dx'             : info.dx,
                'lat_cable'      : 0.0,
                'lon_cable'      : 0.0,
            }

        # 7. Active Processing Path (any_det_on is True)
        if not self.interval_tracker.det_active_prev:
            print("   >>> [DET ON] Sonar detection active")
            self.interval_tracker.det_active_prev = True

        self.idetec += 1

        # Calculate cumulative displacement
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

        # Build mosaic
        self.profiler.start('mosaic')

        (img_det_display, img_det_mask, img_son_display,
        self.img_FLS_tout, self.img_FLS_mask_tout,
        lims_mos, img_full_shape,
        apex_list, apex_col_mean, apex_row_mean, img_before_crop,
        img_polar, img_polar_mask, theta_min, theta_max, r_max) = self.pipeline.update(
            self.img_FLS_tout, self.img_FLS_mask_tout,
            0, self.Nping_mos - 1,
            depx_cum_seg, depy_cum_seg,
            cap_ROV_seg, cap_cable, info,
            cap_ROV_per_ping=cap_ROV_seg
        )

        self.profiler.end('mosaic')

        # Save pre-rotated frame
        lims_mos_orig = list(lims_mos)
        img_det_mask_orig = img_det_mask.copy()
        img_son_display_orig = img_son_display.copy()

        # Run detection
        self.profiler.start('detect')

        cc2, bb2, C_maxi, c, seuil = self.detector.detect(img_det_display, img_det_mask)

        self.profiler.end('detect')
        c_orig = c.copy()

        # Reverse rotation
        if self.flag_rotate_cable == 1:
            c_geo, det_mask_geo, son_geo, det_geo, lims_mos = self.geo.reverse_rotate_to_geo(
                lims_mos, img_full_shape, c, img_det_mask, img_son_display, img_det_display, cap_cable
            )
            if not self.flag_display_rotated:
                cc2, bb2, C_maxi, _ = self.detector.extract_detections(c_geo, det_mask_geo)
                img_son_display = son_geo
                img_det_display = det_geo
            c = c_geo

        # Georeferencing
        x_ref_window = np.array(self.x_FLS_history[-self.Nping_mos:])
        y_ref_window = np.array(self.y_FLS_history[-self.Nping_mos:])

        x_utm_img, y_utm_img = self.geo.get_utm_img(
            lims_mos, img_full_shape, 0, x_ref_window, y_ref_window, info.dx
        )

        p = self.nav_proc._cable_polyfit(np.array(self.cfg.navigation.latlonCable))
        x_utm_cable, y_utm_cable = self.nav_proc._cable_utm(
            np.array([np.min(x_utm_img), np.max(x_utm_img)]),
            np.array([np.min(y_utm_img), np.max(y_utm_img)]),
            p, info.dx
        )

        _, x_cable_img, y_cable_img = self.geo.get_cable_img(
            x_utm_cable, y_utm_cable, x_utm_img, y_utm_img
        )

        if self.flag_rotate_cable == 1 and self.flag_display_rotated:
            H_full, W_full = img_full_shape
            center = (W_full / 2.0, H_full / 2.0)
            angle = cap_cable - 90.0
            M_fwd = cv2.getRotationMatrix2D(center, angle, 1.0)
            imini_r, imaxi_r, jmini_r, jmaxi_r = lims_mos_orig
            H_cropped = imaxi_r - imini_r
            cols = x_cable_img / dx_val
            rows = H_cropped - 1 - (y_cable_img / dx_val)
            cols_full = cols + jmini_r
            rows_full = rows + imini_r
            rotated_cols = []
            rotated_rows = []
            for col_f, row_f in zip(cols_full, rows_full):
                pt = M_fwd @ np.array([col_f, row_f, 1.0])
                rotated_cols.append(pt[0] - jmini_r)
                rotated_rows.append(pt[1] - imini_r)
            x_cable_img = np.array(rotated_cols) * dx_val
            y_cable_img = (H_cropped - 1 - np.array(rotated_rows)) * dx_val


        # Run tracker
        self.profiler.start('track')

        ddmin_res, _, iddmin, delta_y_cable = self.nav_proc._cable_sonar_distance(
            np.array([curr_x_FLS]), np.array([curr_y_FLS]), x_utm_cable, y_utm_cable
        )

        curr_ddmin       = float(ddmin_res[0])
        diff_ddmin       = curr_ddmin - self.prev_ddmin if self.iping >= self.Nping_mos else 0.0
        dep_th_mod_iping = float(self.nav_proc._dep_th_mod(iddmin, delta_y_cable, 1)[0])

        if self.flag_interval == 1:
            delta_cap_FLS = float(self.cfg.navigation.delta_cap_FLS)
            if self.flag_rotate_cable == 1:
                psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
            else:
                psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))
            
            cc2_res, bb2_res, tracked_arr, det_on = self.interval_tracker.update(
                self.iping, curr_x_FLS, curr_y_FLS, psi_cur,
                img_det_mask_orig, img_son_display_orig, c_orig, seuil,
                self.detector, info, self.geo, self.nav_proc,
                apex_col_mean, apex_row_mean
            )
            cc2 = cc2_res
            bb2 = bb2_res
            tracked_temp = tracked_arr
            flag_OK_val = 1 if (tracked_arr is not None and len(tracked_arr) > 0) else (0 if any_det_on else -1)
        else:
            result_tracker = self.tracker.update(
                cc2, bb2, self.iping,
                diff_ddmin, curr_ddmin, dep_th_mod_iping,
                info.dx, y_utm_img, y_cable_img
            )
            tracked_temp = result_tracker.temp
            flag_OK_val = result_tracker.flag_OK

        self.profiler.end('track')
        self.profiler.end('total')

        # Commit timing
        self.profiler.commit(self.iping - 1)

        # Print status
        if (self.iping - 1) % 10 == 0 and (self.iping - 1) > 0:
            self.profiler.report()

        # Update distance
        self.prev_ddmin = curr_ddmin

        # Save history
        self.x_FLS_history.pop(0)
        self.y_FLS_history.pop(0)
        self.cap_ROV_history.pop(0)
        self.det_on_history.pop(0)

        # Save KML track
        lat_detec = 0.0
        lon_detec = 0.0
        Centre_encours = tracked_temp
        if flag_OK_val == 1 and isinstance(Centre_encours, np.ndarray) and Centre_encours.ndim == 2:
            Centre_for_utm = Centre_encours
            if self.flag_interval == 1 and self.flag_rotate_cable == 1:
                # Rotate from cable-aligned cropped coordinates to geo-oriented cropped coordinates
                H_full, W_full = img_full_shape
                center = (W_full / 2.0, H_full / 2.0)
                reverse_angle = 90.0 - cap_cable
                M = cv2.getRotationMatrix2D(center, reverse_angle, 1.0)
                
                imini_r, _, jmini_r, _ = lims_mos_orig
                imini_g, _, jmini_g, _ = lims_mos
                
                Centre_geo = []
                for ii in range(len(Centre_encours)):
                    col_full = Centre_encours[ii, 0] + jmini_r
                    row_full = Centre_encours[ii, 1] + imini_r
                    pt_rot = M @ np.array([col_full, row_full, 1.0])
                    col_geo = pt_rot[0] - jmini_g
                    row_geo = pt_rot[1] - imini_g
                    Centre_geo.append([col_geo, row_geo])
                Centre_geo_arr = np.array(Centre_geo)
                Centre_for_utm = Centre_geo_arr
                if not self.flag_display_rotated:
                    tracked_temp = Centre_geo_arr

            for ii in range(len(Centre_for_utm)):
                x_enc = float(Centre_for_utm[ii, 0]) * info.dx
                y_enc = float(Centre_for_utm[ii, 1]) * info.dx
                self.x_utm_detec.append(x_enc + float(x_utm_img[0]))
                self.y_utm_detec.append(-y_enc + float(y_utm_img[-1]))
            # Convert last point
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
            'contours'       : self.detector.last_contours,
            'tracked'        : tracked_temp,
            'flag_OK'        : flag_OK_val,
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
            'lat_cable'      : lat_detec,
            'lon_cable'      : lon_detec,
        }

    def _write_kml_file(self, path: str, lats, lons, name="cable_detections"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<kml xmlns="http://www.opengis.net/kml/2.2">\n<Document>\n')
            f.write(f'  <name>{name}</name>\n')
            for i, (lat, lon) in enumerate(zip(lats, lons)):
                f.write(f'  <Placemark><name>{i}</name>')
                f.write(f'<Point><coordinates>{float(lon):.8f},{float(lat):.8f},0</coordinates></Point>')
                f.write('</Placemark>\n')
            f.write('</Document>\n</kml>\n')


    def save_kml(self, path: str):
        cable_unc = float(getattr(self.cfg.tracking, 'cable_uncertainty', 2.0))
        if self.flag_interval == 1:
            final_world_tracks, candidate_world = self.interval_tracker.get_final_results()
            combined_all = final_world_tracks + candidate_world
            combined_all.sort(key=lambda x: (x[4], x[2]), reverse=True)
            x_utm_detec = []
            y_utm_detec = []
            if combined_all:
                best_track = combined_all[0]
                w_box = best_track[0]
                theta_w = float(w_box[0].mid())
                rho_w = float(w_box[1].mid())
                
                x_FLS_local = np.array(self.x_FLS_full_history) - self.interval_tracker.first_x_FLS
                for p in range(len(x_FLS_local)):
                    x_usv = x_FLS_local[p]
                    x_pt = x_usv
                    y_pt = (rho_w - x_pt * np.cos(theta_w)) / np.sin(theta_w)
                    x_utm_detec.append(x_pt + self.interval_tracker.first_x_FLS)
                    y_utm_detec.append(y_pt + self.interval_tracker.first_y_FLS)

            import datetime
            now_str = datetime.datetime.now().strftime("%b_%d_%Y_%H%M%S")
            path_obj = Path(path).resolve()
            if len(x_utm_detec) > 0:
                x_arr = np.array(x_utm_detec)
                y_arr = np.array(y_utm_detec)
                lats, lons = self.geo.utm2ll(x_arr, y_arr)
                kml_path = (path_obj.parent / f"{now_str}_{path_obj.stem}_interval_unc_{cable_unc:.1f}m.kml").resolve()
                self._write_kml_file(str(kml_path), lats, lons, name=f"cable_detections_unc_{cable_unc:.1f}m")
                print(f"[KML] saved {len(lats)} tracked points to {kml_path}")
                print(f"      >>> Best Track :")
                print(f"          - First Point (Start): Lat = {float(lats[0]):.8f}, Lon = {float(lons[0]):.8f}")
                print(f"          - Last Point (End):    Lat = {float(lats[-1]):.8f}, Lon = {float(lons[-1]):.8f}")
            else:
                print("[KML] No interval detections to save.")

            x_utm_detec_set = []
            y_utm_detec_set = []
            combined_tracks = final_world_tracks + candidate_world
            grouped = defaultdict(list)
            for track in combined_tracks:
                label = track[1]
                key = get_ancestor_key(label)
                grouped[key].append(track)
                
            filtered_combined = []
            for key, group in grouped.items():
                max_p = max(t[4] for t in group)
                for t in group:
                    if t[4] == max_p:
                        filtered_combined.append(t)
            
            filtered_combined.sort(key=lambda x: (x[4], x[2]), reverse=True)
            
            if filtered_combined:
                best_track_set = filtered_combined[0]
                w_box_set = best_track_set[0]
                theta_w_set = float(w_box_set[0].mid())
                rho_w_set = float(w_box_set[1].mid())
                
                x_FLS_local = np.array(self.x_FLS_full_history) - self.interval_tracker.first_x_FLS
                for p_idx in range(len(x_FLS_local)):
                    x_usv = x_FLS_local[p_idx]
                    x_pt = x_usv
                    y_pt = (rho_w_set - x_pt * np.cos(theta_w_set)) / np.sin(theta_w_set)
                    x_utm_detec_set.append(x_pt + self.interval_tracker.first_x_FLS)
                    y_utm_detec_set.append(y_pt + self.interval_tracker.first_y_FLS)

            if len(x_utm_detec_set) > 0:
                x_arr_set = np.array(x_utm_detec_set)
                y_arr_set = np.array(y_utm_detec_set)
                lats_set, lons_set = self.geo.utm2ll(x_arr_set, y_arr_set)
                kml_path_set = (path_obj.parent / f"{now_str}_{path_obj.stem}_interval_set_unc_{cable_unc:.1f}m.kml").resolve()
                self._write_kml_file(str(kml_path_set), lats_set, lons_set, name=f"cable_detections_set_unc_{cable_unc:.1f}m")
                print(f"[KML] saved {len(lats_set)} set-based tracked points to {kml_path_set}")
                print(f"      >>> Set-based Best Track:")
                print(f"          - First Point (Start): Lat = {float(lats_set[0]):.8f}, Lon = {float(lons_set[0]):.8f}")
                print(f"          - Last Point (End):    Lat = {float(lats_set[-1]):.8f}, Lon = {float(lons_set[-1]):.8f}")
            else:
                print("[KML] No set-based interval detections to save.")
        else:
            if len(self.x_utm_detec) == 0:
                print("[KML] No detections to save.")
                return
            import datetime
            now_str = datetime.datetime.now().strftime("%b_%d_%Y_%H%M%S")
            path_obj = Path(path).resolve()
            real_path = (path_obj.parent / f"{now_str}_{path_obj.stem}_unc_{cable_unc:.1f}m.kml").resolve()
            x_arr = np.array(self.x_utm_detec)
            y_arr = np.array(self.y_utm_detec)
            lats, lons = self.geo.utm2ll(x_arr, y_arr)
            self._write_kml_file(str(real_path), lats, lons, name=f"cable_detections_unc_{cable_unc:.1f}m")
            print(f"[KML] {len(lats)} detections → {real_path}")
            print(f"      >>> Kalman Track Extents:")
            print(f"          - First Point (Start): Lat = {float(lats[0]):.8f}, Lon = {float(lons[0]):.8f}")
            print(f"          - Last Point (End):    Lat = {float(lats[-1]):.8f}, Lon = {float(lons[-1]):.8f}")


    def save_all_results(self, out_dir: str = "save_temp"):
        """Save PNG, TXT, KML results to out_dir (same as main_offline.py)"""
        from blueview_ros.core.visualization.sonar_viewer import plot_tracker_results
        import datetime

        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        time_prefix = datetime.datetime.now().strftime("%b_%d_%Y_%H%M%S")

        # Save KML
        self.save_kml(str(out_path / "cable_detections.kml"))

        # Plot tracker results
        if self.flag_interval == 1 and hasattr(self, 'interval_tracker'):
            try:
                final_world_tracks, candidate_world = self.interval_tracker.get_final_results()
                combined_tracks = final_world_tracks + candidate_world

                if not combined_tracks:
                    print("[save_all_results] No tracks found, skipping plot_tracker_results")
                    return

                # Format plot data
                x_FLS_array = np.array(self.x_FLS_full_history)
                y_FLS_array = np.array(self.y_FLS_full_history)
                x_FLS_local = x_FLS_array - x_FLS_array[0]
                y_FLS_local = y_FLS_array - y_FLS_array[0]
                x_ref = x_FLS_array[0]
                y_ref = y_FLS_array[0]

                iping_start = 0
                iping_end = len(x_FLS_local) - 1

                # Load prior coordinates
                x_cable_local = None
                y_cable_local = None
                try:
                    cable_coords = np.array(self.cfg.navigation.latlonCable)
                    if len(cable_coords) > 0:
                        x_utm, y_utm = [], []
                        for lat, lon in cable_coords:
                            xu, yu = self.geo.ll2utm(lat, lon)
                            x_utm.append(xu)
                            y_utm.append(yu)
                        x_utm_arr = np.array(x_utm)
                        y_utm_arr = np.array(y_utm)
                        x_cable_local = x_utm_arr - x_ref
                        y_cable_local = y_utm_arr - y_ref
                except Exception as e:
                    print(f"[save_all_results] Warning: Could not load cable coordinates: {e}")

                results_log = {}

                # Standard plot
                print("[save_all_results] Generating standard results plot...")
                plot_tracker_results(
                    final_world_tracks=combined_tracks,
                    cfg=self.cfg,
                    x_FLS_local=x_FLS_local,
                    y_FLS_local=y_FLS_local,
                    results_log=results_log,
                    iping_start=iping_start,
                    iping_end=iping_end,
                    time_prefix=time_prefix,
                    out_dir=out_path,
                    x_ref=x_ref,
                    y_ref=y_ref,
                    x_cable_local=x_cable_local,
                    y_cable_local=y_cable_local,
                    cable_coords_npy_path="cable_coords.npy",
                    top_n=100,
                    group_by_set=False,
                    info=None
                )

                # Set-based plot
                print("[save_all_results] Generating set-based results plot...")
                plot_tracker_results(
                    final_world_tracks=combined_tracks,
                    cfg=self.cfg,
                    x_FLS_local=x_FLS_local,
                    y_FLS_local=y_FLS_local,
                    results_log=results_log,
                    iping_start=iping_start,
                    iping_end=iping_end,
                    time_prefix=time_prefix,
                    out_dir=out_path,
                    x_ref=x_ref,
                    y_ref=y_ref,
                    x_cable_local=x_cable_local,
                    y_cable_local=y_cable_local,
                    cable_coords_npy_path="cable_coords.npy",
                    top_n=100,
                    group_by_set=True,
                    info=None
                )

                print(f"[save_all_results] ✅ All results saved to {out_path}")

            except Exception as e:
                print(f"[save_all_results] Error generating plots: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("[save_all_results] Interval tracking not enabled, skipping PNG/TXT generation")

