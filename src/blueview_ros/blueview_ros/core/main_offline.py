# main_offline.py

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import faulthandler
faulthandler.enable()

import sys
from pathlib import Path

# Add package directories to sys.path to support standalone execution
core_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(core_dir))
sys.path.insert(0, str(core_dir.parent.parent))

import numpy as np


from config import ConfigLoader
from sources.blueview_file import BlueViewFile
from processing.normalization import Normalizer
from processing.navigation import NavigationProcessor
from processing.pipeline import ProcessPipeline
from processing.mosaic import imrotate
from config import TemplateManager
from detection.cable_detector import CableDetector
from tracking.cable_tracker import CableTracker
from tracking import run_continuous_tracker
from visualization.sonar_viewer import SonarViewer, write_kml, plot_tracker_results, get_ancestor_key
from utils.geo_converter import GeoConverter

import cv2
import time



# ------------------------------------------------------------------ #
# main function
# ------------------------------------------------------------------ #

def main():
    cfg = ConfigLoader().cfg

    # ------------------------------------------------------------------ #
    # initialization
    # ------------------------------------------------------------------ #
    out_dir = Path(cfg.mosaic.loc_save)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # objects generation
    # ------------------------------------------------------------------ #
    src        = BlueViewFile(cfg)
    normalizer = Normalizer(cfg)
    nav_proc   = NavigationProcessor(cfg)
    pipeline   = ProcessPipeline(cfg, normalizer, src)
    tmpl_mgr   = TemplateManager(cfg)
    detector   = CableDetector(cfg, tmpl_mgr)
    tracker    = CableTracker(cfg)
    tracker_polar = CableTracker(cfg)
    viewer = SonarViewer()
    flag_polar = int(cfg.mosaic.get('flag_polar', 0))
    Nping_mos = int(cfg.mosaic.Nping_mos)                                  # MATLAB: Nping_mos

    with src:

        # ------------------------------------------------------------------ #
        # data load + navigation processing
        # ------------------------------------------------------------------ #
        #1
        info = src.info
        nav  = src.read_navi()

        cap_ROV = np.asarray(nav['cap_ROV'], dtype=np.float64)             # MATLAB: cap_ROV
        #2
        nav_result  = nav_proc.process(nav, info)
        x_FLS       = nav_result.x_FLS                                     # MATLAB: x_FLS
        y_FLS       = nav_result.y_FLS                                     # MATLAB: y_FLS
        depx_cum    = nav_result.depx_cum                                   # MATLAB: depx_cum
        depy_cum    = nav_result.depy_cum                                   # MATLAB: depy_cum
        cap_cable   = nav_result.cap_cable                                  # MATLAB: cap_cable
        ddmin       = nav_result.ddmin_cableFLS                             # MATLAB: ddmin_cableFLS
        diff_ddmin  = nav_result.diff_ddmin_cableFLS                        # MATLAB: diff_ddmin_cableFLS
        dep_th_mod  = nav_result.dep_th_mod                                 # MATLAB: dep_th_mod
        x_utm_cable = nav_result.x_utm_cable                               # MATLAB: x_utm_cable
        y_utm_cable = nav_result.y_utm_cable                               # MATLAB: y_utm_cable
        dx          = info.dx                                               # MATLAB: dx (resol)

        ping_rng  = src.ping_range()
        iping_deb = ping_rng.start                                         # MATLAB: iping_deb
        iping_fin = ping_rng.stop - 1                                      # MATLAB: iping_fin
        pas       = ping_rng.step                                          # MATLAB: pas

        geo               = GeoConverter(cfg)                              # 지오레퍼런싱 객체
        flag_rotate_cable = int(cfg.mosaic.flag_rotate_cable)              # MATLAB: flag_rotate_cable

        print(f"[nav] iping_deb={iping_deb}, iping_fin={iping_fin}, total_ping={info.nbPings}")
        print(f"[nav] pas={pas}, Nping_mos={Nping_mos}, range_tot={info.dx * info.nbrange:.1f}m")
        print(f"[nav] cap_cable={cap_cable:.2f} deg, dx={dx:.4f} m/pix")

        # ------------------------------------------------------------------ #
        # mosaic initialization
        # ------------------------------------------------------------------ #
        range_tot = info.dx * info.nbrange
        flag_FLS_mos = int(cfg.mosaic.flag_FLS_mos)
        if flag_FLS_mos == 1:
            img_FLS_tout, img_FLS_mask_tout = pipeline.init_run(
                iping_deb, cap_ROV, info
            )
            print(f"[init] mosaic init complete ({Nping_mos - 1} pings preloaded")
        else:
            # [Single Ping Mode] initialization skip (no preload)
            img_FLS_tout      = [None] * Nping_mos
            img_FLS_mask_tout = [None] * Nping_mos
            print(f"[init] No mosaic mode")

        # ------------------------------------------------------------------ #
        # KML accumulation initialization
        # ------------------------------------------------------------------ #
        x_utm_detec: list = []  # MATLAB: x_utm_detec
        y_utm_detec: list = []  # MATLAB: y_utm_detec

        idetec = 0                                                         # MATLAB: idetec = 0

        # [Loop Range Adjustment] 
        # 모자이크 모드(1): 마지막 윈도우 채울 핑 부족하면 정지 (iping_fin-(Nping_mos-1)*pas)
        # 단일 핑 모드(0): 끝 핑(iping_fin)까지 정확히 실행
        if flag_FLS_mos == 1:
            iping_loop_fin = iping_fin - (Nping_mos - 1) * pas 
        else:
            iping_loop_fin = iping_fin

        flag_interval = int(cfg.tracking.get('interval', 0))
        if flag_interval == 1:
            from tracking.interval_tracker import IntervalTrackerOnline, world_box_to_fls
            interval_tracker = IntervalTrackerOnline(cfg)

        import signal
        interrupted = False
        def sigint_handler(signum, frame):
            nonlocal interrupted
            interrupted = True
            print("\n[Ctrl+C] Interrupted by user. Gracefully terminating and saving results...")
        
        original_handler = signal.signal(signal.SIGINT, sigint_handler)

        for iping in range(iping_deb, iping_loop_fin + 1, pas):
            if interrupted:
                break
            idetec += 1
            
            curr_x_FLS = x_FLS[iping]
            curr_y_FLS = y_FLS[iping]
            cap_ROV_val = cap_ROV[iping]
            curr_ddmin = ddmin[iping]
            diff_ddmin_val = diff_ddmin[iping] if iping < len(diff_ddmin) else 1.0
            dep_th_mod_iping = dep_th_mod[iping]
            
            # Determine det_on before running heavy pipeline updates
            det_on = True
            if flag_interval == 1:
                if not interval_tracker.prior_initialized:
                    det_on = True
                else:
                    x_local = curr_x_FLS - interval_tracker.first_x_FLS
                    y_local = curr_y_FLS - interval_tracker.first_y_FLS
                    delta_cap_FLS = float(cfg.navigation.delta_cap_FLS)
                    if flag_rotate_cable == 1:
                        psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
                        psi_cur_unrot = psi_cur - np.deg2rad(-90.0 + cap_cable)
                        cable_prior_fls_unrot = world_box_to_fls(interval_tracker.cable_prior, x_local, y_local, psi_cur_unrot)
                        det_on = not (cable_prior_fls_unrot & interval_tracker.fov_box).is_empty()
                    else:
                        psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))
                        cable_prior_fls = world_box_to_fls(interval_tracker.cable_prior, x_local, y_local, psi_cur)
                        det_on = not (cable_prior_fls & interval_tracker.fov_box).is_empty()

            if flag_interval == 1 and not det_on:
                # DET OFF Bypass: skip heavy CPU-bound processing!
                t0 = time.perf_counter()
                t1 = t0; t2 = t0; t3 = t0; t4 = t0
                
                # Keep sliding window buffers updated
                if flag_FLS_mos == 1:
                    iping_fin_mos = iping + Nping_mos - 1
                else:
                    iping_fin_mos = iping

                dist_min_sonar_echant, dist_max_sonar_echant = pipeline._builder._dist_min_max(info)
                img = pipeline._builder._preprocess_ping(
                    iping_fin_mos, dist_min_sonar_echant, dist_max_sonar_echant, info, crop=True
                )
                img_FLS, img_FLS_mask = pipeline._builder._ping_imgFLS(img, iping_fin_mos, cap_ROV, info)
                
                if flag_FLS_mos == 1:
                    img_FLS_tout[-1] = img_FLS
                    img_FLS_mask_tout[-1] = img_FLS_mask
                    if iping != iping_loop_fin:
                        for iii in range(Nping_mos - 1):
                            img_FLS_tout[iii]      = img_FLS_tout[iii + 1]
                            img_FLS_mask_tout[iii] = img_FLS_mask_tout[iii + 1]
                else:
                    img_FLS_tout[0] = img_FLS
                    img_FLS_mask_tout[0] = img_FLS_mask

                dummy_img = np.zeros((10, 10), dtype=np.float32)
                img_son_display = dummy_img
                img_det_display = dummy_img
                img_det_mask_orig = dummy_img
                img_son_display_orig = dummy_img
                c_orig = dummy_img
                cc2 = np.zeros((0, 2))
                bb2 = np.zeros((0, 4))
                tracked_temp = np.zeros((0, 2))
                flag_OK_val = -1
                
                x_utm_img = np.array([curr_x_FLS])
                y_utm_img = np.array([curr_y_FLS])
                x_cable_img = np.array([])
                y_cable_img = np.array([])
                
                delta_cap_FLS = float(cfg.navigation.delta_cap_FLS)
                if flag_rotate_cable == 1:
                    psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
                else:
                    psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))
                    
                interval_tracker.update(
                    iping, curr_x_FLS, curr_y_FLS, psi_cur,
                    dummy_img, dummy_img, dummy_img, 0.0,
                    detector, info, geo, nav_proc,
                    0.0, 0.0
                )
                t5 = time.perf_counter()
            else:
                iping_deb_mos = iping
                if flag_FLS_mos == 1:
                    iping_fin_mos = iping + Nping_mos - 1
                else:
                    iping_fin_mos = iping

                # Slice navigation for the current sliding window
                depx_cum_seg = depx_cum[iping_deb_mos : iping_fin_mos + 1]
                depy_cum_seg = depy_cum[iping_deb_mos : iping_fin_mos + 1]
                cap_ROV_seg  = cap_ROV[iping_deb_mos : iping_fin_mos + 1]

                t0 = time.perf_counter()

                # Build mosaic
                (img_det_display, img_det_mask, img_son_display,
                 img_FLS_tout, img_FLS_mask_tout,
                 lims_mos, img_full_shape,
                 apex_list, apex_col_mean, apex_row_mean, img_before_crop,
                 img_polar, img_polar_mask, theta_min, theta_max, r_max) = pipeline.update(
                    img_FLS_tout, img_FLS_mask_tout,
                    iping_deb_mos, iping_fin_mos,
                    depx_cum, depy_cum,
                    cap_ROV, cap_cable, info,
                    cap_ROV_per_ping=cap_ROV_seg
                )

                # sliding window shift for offline mosaic
                if flag_FLS_mos == 1 and iping != iping_loop_fin:
                    for iii in range(Nping_mos - 1):
                        img_FLS_tout[iii]      = img_FLS_tout[iii + 1]
                        img_FLS_mask_tout[iii] = img_FLS_mask_tout[iii + 1]
                t1 = time.perf_counter()

                # Save pre-rotated frame
                lims_mos_orig = list(lims_mos)
                img_det_mask_orig = img_det_mask.copy()
                img_son_display_orig = img_son_display.copy()

                # Run detection
                cc2, bb2, C_maxi, c, seuil = detector.detect(img_det_display, img_det_mask)
                c_orig = c.copy()
                t2 = time.perf_counter()

                # Reverse rotation
                if flag_rotate_cable == 1:
                    c_geo, det_mask_geo, son_geo, det_geo, lims_mos = geo.reverse_rotate_to_geo(
                        lims_mos, img_full_shape, c, img_det_mask, img_son_display, img_det_display, cap_cable
                    )
                    cc2, bb2, C_maxi, _ = detector.extract_detections(c_geo, det_mask_geo)
                    img_son_display = son_geo
                    img_det_display = det_geo
                    c = c_geo
                t3 = time.perf_counter()

                # Georeferencing
                x_utm_img, y_utm_img = geo.get_utm_img(
                    lims_mos, img_full_shape, iping, x_FLS, y_FLS, info.dx
                )

                _, x_cable_img, y_cable_img = geo.get_cable_img(
                    x_utm_cable, y_utm_cable, x_utm_img, y_utm_img
                )

                # Tracker update
                if flag_interval == 1:
                    delta_cap_FLS = float(cfg.navigation.delta_cap_FLS)
                    if flag_rotate_cable == 1:
                        psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
                    else:
                        psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))

                    cc2_res, bb2_res, tracked_arr, det_on = interval_tracker.update(
                        iping, curr_x_FLS, curr_y_FLS, psi_cur,
                        img_det_mask_orig, img_son_display_orig, c_orig, seuil,
                        detector, info, geo, nav_proc,
                        apex_col_mean, apex_row_mean
                    )
                    cc2 = cc2_res
                    bb2 = bb2_res
                    tracked_temp = tracked_arr
                    flag_OK_val = 1 if (tracked_arr is not None and len(tracked_arr) > 0) else (0 if det_on else -1)
                else:
                    result = tracker.update(
                        cc2, bb2, iping,
                        diff_ddmin  = diff_ddmin_val,
                        ddmin       = curr_ddmin,
                        dep_th_mod  = dep_th_mod_iping,
                        dx          = info.dx,
                        y_utm_img   = y_utm_img,
                        y_cable_img = y_cable_img,
                    )
                    tracked_temp = result.temp
                    flag_OK_val = result.flag_OK
                t4 = time.perf_counter()
                t5 = time.perf_counter()

            pass

            # Reverse rotate coordinates for visualizer / KML if flag_interval == 1 and flag_rotate_cable == 1
            Centre_encours = tracked_temp
            if flag_OK_val == 1 and isinstance(Centre_encours, np.ndarray) and Centre_encours.ndim == 2:
                if flag_interval == 1 and flag_rotate_cable == 1:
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
                    Centre_encours = np.array(Centre_geo)
                    tracked_temp = Centre_encours

                for ii in range(len(Centre_encours)):
                    x_enc = float(Centre_encours[ii, 0]) * info.dx
                    y_enc = float(Centre_encours[ii, 1]) * info.dx
                    x_utm_detec.append(x_enc + float(x_utm_img[0]))
                    y_utm_detec.append(-y_enc + float(y_utm_img[-1]))
                    lats_pt, lons_pt = geo.utm2ll(
                        np.array([x_utm_detec[-1]]),
                        np.array([y_utm_detec[-1]])
                    )
                    viewer.add_detection(float(lats_pt[0]), float(lons_pt[0]))

            # Update viewer
            viewer.update({
                'img_son_display' : img_son_display.copy(),
                'img_det_display' : img_det_display.copy(),
                'cc2'             : cc2,
                'bb2'             : bb2,
                'contours'        : detector.last_contours,
                'tracked'         : tracked_temp,
                'flag_OK'         : flag_OK_val,
                'iping'           : iping,
                'idetec'          : idetec,
                'ddmin'           : curr_ddmin,
                'diff_ddmin'      : diff_ddmin_val,
                'x_cable_img'     : x_cable_img,
                'y_cable_img'     : y_cable_img,
                'x_utm_img'       : x_utm_img,
                'y_utm_img'       : y_utm_img,
                'x_utm_cable'     : x_utm_cable,
                'y_utm_cable'     : y_utm_cable,
                'dx'              : info.dx,
            })
            t6 = time.perf_counter()
            pass

            if idetec % 10 == 0:
                viewer.flush_detections()

        # ------------------------------------------------------------------ #
        # KML saving and plotting
        # ------------------------------------------------------------------ #
        if flag_interval == 1:
            final_world_tracks, candidate_world = interval_tracker.get_final_results()
            final_world_tracks.sort(key=lambda x: (x[4], x[2]), reverse=True)
            candidate_world.sort(key=lambda x: (x[4], x[2]), reverse=True)

            # Save top survived track to KML
            x_utm_detec_int = []
            y_utm_detec_int = []
            combined_all = final_world_tracks + candidate_world
            combined_all.sort(key=lambda x: (x[4], x[2]), reverse=True)
            if combined_all:
                best_track = combined_all[0]
                w_box = best_track[0]
                theta_w = float(w_box[0].mid())
                rho_w = float(w_box[1].mid())
                
                x_FLS_local = nav_result.x_FLS - nav_result.x_FLS[0]
                for p in range(iping_deb, iping_loop_fin + 1, pas):
                    x_usv = x_FLS_local[p]
                    x_pt = x_usv
                    y_pt = (rho_w - x_pt * np.cos(theta_w)) / np.sin(theta_w)
                    x_utm_detec_int.append(x_pt + nav_result.x_FLS[0])
                    y_utm_detec_int.append(y_pt + nav_result.y_FLS[0])

            import re
            import datetime
            file_name = cfg.source.fic_HDF5
            stem = Path(file_name).stem
            match = re.match(r'^([A-Za-z]{3}_\d{1,2}_\d{4}_\d{6})', stem)
            if match:
                base_prefix = match.group(1)
            else:
                base_prefix = stem
            
            now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            time_prefix = f"{base_prefix}_run_{now_str}"

            cable_unc = float(cfg.tracking.get('cable_uncertainty', 2.0))

            if len(x_utm_detec_int) > 0:
                x_arr = np.array(x_utm_detec_int, dtype=np.float64)
                y_arr = np.array(y_utm_detec_int, dtype=np.float64)
                lats, lons = geo.utm2ll(x_arr, y_arr)
                kml_path = out_dir / f"{time_prefix}_interval_cable_result_unc_{cable_unc:.1f}m.kml"
                write_kml(str(kml_path), lats, lons, name=f"cable_detections_unc_{cable_unc:.1f}m")
                print(f"[KML] saved {len(lats)} tracked points to {kml_path}")
                
            # Now, generate Set-based Filtered KML
            x_utm_detec_set = []
            y_utm_detec_set = []
            
            # Group combined tracks by ancestor key
            from collections import defaultdict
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
                
                x_FLS_local = nav_result.x_FLS - nav_result.x_FLS[0]
                for p in range(iping_deb, iping_loop_fin + 1, pas):
                    x_usv = x_FLS_local[p]
                    x_pt = x_usv
                    y_pt = (rho_w_set - x_pt * np.cos(theta_w_set)) / np.sin(theta_w_set)
                    x_utm_detec_set.append(x_pt + nav_result.x_FLS[0])
                    y_utm_detec_set.append(y_pt + nav_result.y_FLS[0])

            if len(x_utm_detec_set) > 0:
                x_arr_set = np.array(x_utm_detec_set, dtype=np.float64)
                y_arr_set = np.array(y_utm_detec_set, dtype=np.float64)
                lats_set, lons_set = geo.utm2ll(x_arr_set, y_arr_set)
                kml_path_set = out_dir / f"{time_prefix}_interval_cable_result_set_unc_{cable_unc:.1f}m.kml"
                write_kml(str(kml_path_set), lats_set, lons_set, name=f"cable_detections_set_unc_{cable_unc:.1f}m")
                print(f"[KML] saved {len(lats_set)} set-based tracked points to {kml_path_set}")

            x_cable_local = nav_result.x_utm_cable - nav_result.x_FLS[0]

            y_cable_local = nav_result.y_utm_cable - nav_result.y_FLS[0]

            # 1) Plot Original Standard results
            plot_tracker_results(
                final_world_tracks=final_world_tracks + candidate_world,
                cfg=cfg,
                x_FLS_local=nav_result.x_FLS - nav_result.x_FLS[0],
                y_FLS_local=nav_result.y_FLS - nav_result.y_FLS[0],
                results_log={},
                iping_start=iping_deb,
                iping_end=iping_loop_fin,
                time_prefix=time_prefix,
                out_dir=out_dir,
                x_ref=nav_result.x_FLS[0],
                y_ref=nav_result.y_FLS[0],
                x_cable_local=x_cable_local,
                y_cable_local=y_cable_local,
                cable_coords_npy_path="cable_coords.npy",
                top_n=100,
                group_by_set=False,
                info=info
            )

            # 2) Plot Set-based Filtered results
            plot_tracker_results(
                final_world_tracks=final_world_tracks + candidate_world,
                cfg=cfg,
                x_FLS_local=nav_result.x_FLS - nav_result.x_FLS[0],
                y_FLS_local=nav_result.y_FLS - nav_result.y_FLS[0],
                results_log={},
                iping_start=iping_deb,
                iping_end=iping_loop_fin,
                time_prefix=time_prefix,
                out_dir=out_dir,
                x_ref=nav_result.x_FLS[0],
                y_ref=nav_result.y_FLS[0],
                x_cable_local=x_cable_local,
                y_cable_local=y_cable_local,
                cable_coords_npy_path="cable_coords.npy",
                top_n=100,
                group_by_set=True,
                info=info
            )
        else:
            if len(x_utm_detec) > 0:
                x_arr = np.array(x_utm_detec, dtype=np.float64)
                y_arr = np.array(y_utm_detec, dtype=np.float64)
                lats, lons = geo.utm2ll(x_arr, y_arr)
                kml_path = out_dir / "cable_detections.kml"
                write_kml(str(kml_path), lats, lons)
                print(f"[KML] save {len(lats)} detections → {kml_path}")
            else:
                print("[KML] No detections to save.")

        signal.signal(signal.SIGINT, original_handler)

        viewer.replay()
        viewer.close()


if __name__ == "__main__":
    main()