# main_gradient_offline.py
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import faulthandler
faulthandler.enable()

import sys
from pathlib import Path

core_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(core_dir))
sys.path.insert(0, str(core_dir.parent.parent))

import numpy as np
import pickle
import signal
import time

from config import cfg_data
from sources.raw_file_source import RawFileSource
from processing.normalization import Normalizer
from processing.navigation import NavigationProcessor
from processing.pipeline import ProcessPipeline


def main():
    cfg = cfg_data
    cfg.mosaic['flag_polar'] = 1

    save_loc = getattr(cfg, 'gradient_tracking', {}).get('loc_save', './gradient_save')
    save_temp_dir = Path(save_loc) if Path(save_loc).is_absolute() else core_dir / save_loc
    save_temp_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("      Polar Gradient Cable Detection & Tracking (Offline)        ")
    print("=================================================================")

    # 1. Open RawFileSource FIRST to initialize SDK before importing OpenCV/Matplotlib
    src = RawFileSource(cfg)

    with src:
        # Import modules after SDK initialization
        from tracking.gradient_tracker import PolarGradientTracker
        from visualization.gradient_viewer import GradientViewer, plot_gradient_world_map
        from tracking.interval_tracker import IntervalTrackerOnline, world_box_to_fls
        from utils.geo_converter import GeoConverter

        normalizer = Normalizer(cfg)
        nav_proc = NavigationProcessor(cfg)
        pipeline = ProcessPipeline(cfg, normalizer, src)
        geo = GeoConverter(cfg)

        info = src.info
        nav = src.read_navi()

        cap_ROV = np.asarray(nav['cap_ROV'], dtype=np.float64)
        nav_result = nav_proc.process(nav, info)
        x_FLS = nav_result.x_FLS
        y_FLS = nav_result.y_FLS
        depx_cum = nav_result.depx_cum
        depy_cum = nav_result.depy_cum
        cap_cable = nav_result.cap_cable
        dx = info.dx

        ping_rng = src.ping_range()
        iping_deb = ping_rng.start
        iping_fin = ping_rng.stop - 1
        pas = ping_rng.step

        flag_FLS_mos = int(cfg.mosaic.flag_FLS_mos)
        Nping_mos = int(cfg.mosaic.Nping_mos)

        if flag_FLS_mos == 1:
            img_FLS_tout, img_FLS_mask_tout = pipeline.init_run(iping_deb, cap_ROV, info)
            iping_loop_fin = iping_fin - (Nping_mos - 1) * pas
            print(f"[init] Mosaic init complete ({Nping_mos - 1} pings preloaded)")
        else:
            img_FLS_tout = [None] * Nping_mos
            img_FLS_mask_tout = [None] * Nping_mos
            iping_loop_fin = iping_fin

        print(f"[Dataset Info] pings={iping_deb}..{iping_loop_fin} (step={pas}), total={info.nbPings}, dx={dx:.4f}m/px")

        # Ground truth cable coordinates directly from cfg.navigation.latlonCable
        cable_coords = getattr(cfg.navigation, 'latlonCable', [])

        t_stamp = time.strftime("%b_%d_%H-%M-%S")
        loc_save = getattr(cfg.gradient_tracking, 'loc_save', './gradient_save')
        save_temp_dir = Path(loc_save) if Path(loc_save).is_absolute() else core_dir / loc_save
        save_temp_dir.mkdir(parents=True, exist_ok=True)

        tracker = PolarGradientTracker(cfg=cfg)
        viewer = GradientViewer()

        flag_interval = int(cfg.tracking.get('interval', 0))
        if flag_interval == 1:
            interval_tracker = IntervalTrackerOnline(cfg)

        det_active_prev = False
        chapter_count = 0
        prev_nav = None
        last_pol_img = None

        interrupted = False
        def sigint_handler(signum, frame):
            nonlocal interrupted
            interrupted = True
            print("\n[Interrupt] Gracefully stopping ping loop...")

        enable_viewer = int(cfg.visualization.get('enable_viewer', 1))
        update_interval = int(cfg.visualization.get('update_interval', 1))

        for iping in range(iping_deb, iping_loop_fin + 1, pas):
            if interrupted:
                break

            curr_x_FLS = x_FLS[iping] if iping < len(x_FLS) else 0.0
            curr_y_FLS = y_FLS[iping] if iping < len(y_FLS) else 0.0
            cap_ROV_val = cap_ROV[iping] if iping < len(cap_ROV) else 0.0

            # 2. Determine DET ON / OFF status
            det_on = True
            if flag_interval == 1:
                if not interval_tracker.prior_initialized:
                    interval_tracker.first_x_FLS = curr_x_FLS
                    interval_tracker.first_y_FLS = curr_y_FLS
                    interval_tracker.init_prior(curr_x_FLS, curr_y_FLS, geo, nav_proc)

                    # Expand FOV range to match dist_min_sonar ~ info.range_tot and set cable uncertainty to 2.0m
                    import codac as cd
                    cable_uncertainty = 2.0
                    rho_mid = float(interval_tracker.cable_prior[1].mid())
                    interval_tracker.cable_prior[1] = cd.Interval(rho_mid - cable_uncertainty, rho_mid + cable_uncertainty)

                    interval_tracker.theta_fov_min = np.deg2rad(25.0)
                    interval_tracker.theta_fov_max = np.deg2rad(155.0)
                    interval_tracker.r_min = float(getattr(cfg.mosaic, 'dist_min_sonar', 3.0))
                    interval_tracker.r_max = float(info.range_tot) if hasattr(info, 'range_tot') and info.range_tot > 0 else 10.0
                    interval_tracker.fov_box = cd.IntervalVector([
                        cd.Interval(interval_tracker.theta_fov_min, interval_tracker.theta_fov_max),
                        cd.Interval(interval_tracker.r_min, interval_tracker.r_max)
                    ])

                x_local = curr_x_FLS - interval_tracker.first_x_FLS
                y_local = curr_y_FLS - interval_tracker.first_y_FLS
                delta_cap_FLS = float(cfg.navigation.delta_cap_FLS)
                flag_rotate_cable = int(cfg.mosaic.flag_rotate_cable)
                if flag_rotate_cable == 1:
                    psi_cur = np.deg2rad(-90.0 + cap_cable + cap_ROV_val - delta_cap_FLS)
                    psi_cur_unrot = psi_cur - np.deg2rad(-90.0 + cap_cable)
                    cable_prior_fls_unrot = world_box_to_fls(interval_tracker.cable_prior, x_local, y_local, psi_cur_unrot)
                    det_on = not (cable_prior_fls_unrot & interval_tracker.fov_box).is_empty()
                else:
                    psi_cur = np.deg2rad(-(-cap_ROV_val + delta_cap_FLS))
                    cable_prior_fls = world_box_to_fls(interval_tracker.cable_prior, x_local, y_local, psi_cur)
                    det_on = not (cable_prior_fls & interval_tracker.fov_box).is_empty()

            # 3. Handle Chapter Transitions (DET ON -> DET OFF)
            if det_on and not det_active_prev:
                chapter_count += 1
                det_on_ping_count = 0
                tracker.reset_chapter(chapter_count)
                print(f"[Chapter #{chapter_count}] DET ON Started at Ping {iping}")

            elif not det_on and det_active_prev:
                chapter_top = tracker.finalize_chapter(top_n_chapter=100)
                print(f"[Chapter #{chapter_count}] DET OFF Ended at Ping {iping} -> Extracted {len(chapter_top)} Top Tracks")

            det_active_prev = det_on

            # 4. Generate Mosaic / Polar Image & Render Viewer
            current_blobs = []
            top_ranked = []

            if det_on:
                det_on_ping_count += 1
                iping_deb_mos = iping
                iping_fin_mos = iping + Nping_mos - 1 if flag_FLS_mos == 1 else iping

                depx_cum_seg = depx_cum[iping_deb_mos : iping_fin_mos + 1]
                depy_cum_seg = depy_cum[iping_deb_mos : iping_fin_mos + 1]
                cap_ROV_seg  = cap_ROV[iping_deb_mos : iping_fin_mos + 1]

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

                if flag_FLS_mos == 1 and iping != iping_loop_fin:
                    for iii in range(Nping_mos - 1):
                        img_FLS_tout[iii]      = img_FLS_tout[iii + 1]
                        img_FLS_mask_tout[iii] = img_FLS_mask_tout[iii + 1]
                    next_ping_idx = iping + Nping_mos
                    if next_ping_idx <= iping_fin:
                        next_raw = src.read_ping(next_ping_idx)
                        if next_raw is not None:
                            img_arr = next_raw.img if hasattr(next_raw, 'img') else np.array(next_raw)
                            img_FLS_tout[-1] = img_arr
                            img_FLS_mask_tout[-1] = (img_arr > 0).astype(np.uint8)

                pol_img  = img_polar.copy().astype(np.float32) if img_polar is not None else img_son_display.copy().astype(np.float32)
                pol_mask = img_polar_mask.copy().astype(np.uint8) if img_polar_mask is not None else (img_det_mask > 0).astype(np.uint8)
                last_pol_img = pol_img

                # 5. Run Polar Gradient Tracking
                current_blobs, top_ranked = tracker.process_ping(
                    img_son=pol_img,
                    img_mask=pol_mask,
                    iping=iping,
                    rov_x=curr_x_FLS,
                    rov_y=curr_y_FLS,
                    heading_deg=cap_ROV_val,
                    prev_nav=prev_nav,
                    dx_res=info.dx,
                    theta_min_deg=-info.theta_ouv / 2.0,
                    theta_max_deg=info.theta_ouv / 2.0,
                    r_max_m=info.range_tot
                )

                # 6. Render Live 3-Panel Display (DET ON) - Skip initial pings of DET ON chapter
                warmup_stable = (det_on_ping_count >= 11) and (iping >= iping_deb + Nping_mos)
                if enable_viewer == 1 and warmup_stable and (iping % update_interval == 0 or iping == iping_loop_fin):
                    combined = viewer.render_frame(pol_img, current_blobs, top_ranked, tracker.track_colors, chapter_count, iping=iping, det_on=True)
                    key = viewer.show(combined, wait_ms=1)
                    if key == 27 or key == ord('q'): # ESC or q
                        print("\n[User Quit] Escaping ping loop...")
                        break
            else:
                # DET OFF Bypass: render black screen only every 10 pings for maximum speed
                if enable_viewer == 1 and (iping % 10 == 0 or iping == iping_loop_fin):
                    dummy_img = np.zeros((160, 160), dtype=np.float32)
                    combined = viewer.render_frame(dummy_img, [], [], tracker.track_colors, chapter_count, iping=iping, det_on=False)
                    key = viewer.show(combined, wait_ms=1)
                    if key == 27 or key == ord('q'): # ESC or q
                        print("\n[User Quit] Escaping ping loop...")
                        break

            prev_nav = {'x': curr_x_FLS, 'y': curr_y_FLS, 'heading': cap_ROV_val}

        # Finalize open chapter if loop finishes while active
        if det_active_prev and tracker.chapter_active:
            chapter_top = tracker.finalize_chapter(top_n_chapter=50)
            print(f"[Chapter #{chapter_count}] Finalized at dataset end -> Extracted {len(chapter_top)} Top Tracks")

        viewer.close()

        # 7. Export Results & Save World Map PNG
        global_history = tracker.global_chapter_history
        print(f"\n=================================================================")
        print(f" Processing Complete: Total Chapters = {chapter_count}, Total Top Tracks = {len(global_history)}")
        print(f"=================================================================")

        # Save History CSV (Replacing PKL)
        import csv
        csv_path = save_temp_dir / f'{t_stamp}_gradient_tracks_history.csv'
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['rank', 'chapter_idx', 'track_id', 'score', 'age', 'ping', 'polar_cx', 'polar_cy', 'world_utm_x', 'world_utm_y'])
            for idx, item in enumerate(global_history):
                rank = idx + 1
                ch_idx = item['chapter_idx']
                tid = item['tid']
                score = item['score']
                age = item['age']
                for h in item['history']:
                    ping_num = h.get('iping', -1)
                    bcx, bcy = h.get('blob_cx', 0.0), h.get('blob_cy', 0.0)
                    wcx, wcy = h.get('world_cx', 0.0), h.get('world_cy', 0.0)
                    writer.writerow([rank, ch_idx, tid, f"{score:.2f}", age, ping_num, f"{bcx:.2f}", f"{bcy:.2f}", f"{wcx:.4f}", f"{wcy:.4f}"])
        print(f"[Saved Track History CSV] {csv_path}")

        # Save Detailed Text Summary with Full Trajectory History
        txt_path = save_temp_dir / f'{t_stamp}_gradient_summary.txt'
        with open(txt_path, 'w') as f:
            f.write("=========================================================\n")
            f.write(" Configuration Settings\n")
            f.write("=========================================================\n")
            f.write(f"Nping_mos: {cfg.mosaic.get('Nping_mos', 5)}\n")
            f.write(f"dist_min_sonar: {cfg.mosaic.get('dist_min_sonar', 3)}\n")
            f.write(f"dist_max_sonar: {cfg.mosaic.get('dist_max_sonar', -1)}\n\n")
            
            f.write("gradient_tracking:\n")
            gt_cfg = getattr(cfg, 'gradient_tracking', {})
            params = ['border_px', 'ksize', 'grad_percentile', 'min_area', 'r_thresh_margin', 'along_margin', 'max_miss', 'min_age', 'dir_thresh', 'w_length', 'w_thinness', 'top_k']
            for p in params:
                val = gt_cfg.get(p, getattr(tracker, p, 'N/A'))
                f.write(f"  {p}: {val}\n")
            f.write("=========================================================\n\n")

            f.write("=========================================================\n")
            f.write(" Extracted Cable Trajectory History Details\n")
            f.write("=========================================================\n")
            f.write(f"Total Chapters: {chapter_count}\n")
            f.write(f"Total Top Tracks Extracted: {len(global_history)}\n\n")

            for idx, item in enumerate(global_history):
                f.write(f"---------------------------------------------------------\n")
                f.write(f"Track #{idx+1} (Chapter {item['chapter_idx']} | TrackID: {item['tid']})\n")
                f.write(f"  Score: {item['score']:.2f} | Age: {item['age']} | MaxLen: {item['max_length']:.1f}\n")
                f.write(f"  Trajectory History ({len(item['history'])} pings):\n")
                f.write("    [Ping]      [Polar CX, CY]              [World UTM X, Y]\n")
                for h in item['history']:
                    ping_num = h.get('iping', -1)
                    bcx, bcy = h.get('blob_cx', 0.0), h.get('blob_cy', 0.0)
                    wcx, wcy = h.get('world_cx', 0.0), h.get('world_cy', 0.0)
                    f.write(f"    Ping {ping_num:<6d} | ({bcx:6.1f}, {bcy:6.1f})      | ({wcx:10.3f}, {wcy:10.3f})\n")
                f.write("\n")
        print(f"[Saved Text Summary] {txt_path}")

        # Save World Map PNG
        flag_plot_gt_coords = int(cfg.visualization.get('flag_plot_gt_coords', 0))
        map_png_path = save_temp_dir / f'{t_stamp}_gradient_world_map.png'
        plot_gradient_world_map(global_history, cable_coords=cable_coords, out_png_path=str(map_png_path), geo=geo, x_FLS=x_FLS, y_FLS=y_FLS, flag_plot_gt_coords=flag_plot_gt_coords)

if __name__ == '__main__':
    main()
