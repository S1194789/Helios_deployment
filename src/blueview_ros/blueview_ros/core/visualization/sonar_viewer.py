# visualization/sonar_viewer.py

import cv2
import numpy as np

class SonarViewer:
    def __init__(self, cfg=None, **kwargs):
        self._cfg = cfg
        self.vmin = 0
        self.vmax = 3000
        
        # Create LUT colormap
        from config import config_path
        import scipy.io
        import os
        
        self.lut = None
        try:
            sand_path = config_path("data/sand3.mat")
            if os.path.exists(sand_path):
                mat = scipy.io.loadmat(sand_path)
                for key, val in mat.items():
                    if not key.startswith('_') and isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[1] == 3:
                        lut_rgb = np.clip(val, 0, 1) * 255.0
                        lut_bgr = lut_rgb[:, ::-1] # RGB to BGR
                        self.lut = lut_bgr.astype(np.uint8).reshape(256, 1, 3)
                        break
        except Exception as e:
            print(f"[SonarViewer] Warning: Could not load sand3.mat: {e}")
            
        if self.lut is None:
            # Fallback if file missing
            self.lut = np.zeros((256, 1, 3), dtype=np.uint8)
            for i in range(256):
                val = i / 255.0
                r = min(255, int(val * 255 * 1.5))
                g = min(255, int(val * 255 * 1.2))
                b = min(255, int(val * 255 * 0.8))
                self.lut[i, 0, :] = [b, g, r] # BGR format
                
        print("[SonarViewer] Initialized OpenCV Viewer")
        
    def _apply_cmap(self, img):
        if img is None or img.size == 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)

        if img.dtype == np.uint8:
            norm = img
        else:
            # Normalize image
            norm = np.clip((img - self.vmin) / (self.vmax - self.vmin) * 255, 0, 255).astype(np.uint8)

        # Apply colormap
        color = cv2.applyColorMap(norm, self.lut)
        return color

    def update(self, r):
        img_son = r.get('img_son_display')
        img_det = r.get('img_det_display')

        if img_son is None or img_det is None:
            print(f"[WARNING] update() aborted: img_son={img_son is not None}, img_det={img_det is not None}")
            return

        flag_OK = r.get('flag_OK', -1)
        if flag_OK == -1:
            target_h = 700
            target_w = 700
            vis_son = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            vis_det = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            # Draw text
            cv2.putText(
                vis_son, "DET OFF", (180, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4, cv2.LINE_AA
            )
            cv2.putText(
                vis_son, "Sonar inactive (Out of FOV)", (100, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA
            )
            
            cv2.putText(
                vis_det, "DET OFF", (180, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4, cv2.LINE_AA
            )
            cv2.putText(
                vis_det, f"ping: {r.get('iping', 0)}", (240, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA
            )
            
            combined = np.hstack((vis_son, vis_det))
            self.last_combined = combined
            self.last_det = vis_det
            
            display_img = combined
            display_width = 1400
            scale = display_width / combined.shape[1]
            
            try:
                if getattr(self, '_window_initialized', False) is False:
                    cv2.namedWindow("Helios live Viewer", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Helios live Viewer", display_width, int(combined.shape[0] * scale))
                    self._window_initialized = True
                    print("[SonarViewer] Window initialized")

                cv2.imshow("Helios live Viewer", display_img)
                cv2.waitKey(1)
            except Exception as e:
                print(f"[ERROR] cv2.imshow failed: {e}")
            return
            
        # Panel width
        target_w = 700
        h_orig, w_orig = img_son.shape[:2]
        scale_factor = target_w / w_orig
        target_h = int(h_orig * scale_factor)
        
        if w_orig != target_w:
            img_son_resized = cv2.resize(img_son, (target_w, target_h))
            img_det_resized = cv2.resize(img_det, (target_w, target_h))
        else:
            img_son_resized = img_son
            img_det_resized = img_det
            
        vis_son = self._apply_cmap(img_son_resized)
        vis_det = self._apply_cmap(img_det_resized)
        
        cc2     = r.get('cc2')
        bb2     = r.get('bb2')
        tracked = r.get('tracked')
        x_cable = r.get('x_cable_img')
        y_cable = r.get('y_cable_img')
        dx      = r.get('dx', 1.0)
        flag_OK = r.get('flag_OK', -1)
        iping   = r.get('iping', 0)
        
        # Draw bounding boxes
        if isinstance(bb2, np.ndarray) and len(bb2) > 0:
            for x, y, w, h in bb2:
                cv2.rectangle(vis_det, 
                              (int(x * scale_factor), int(y * scale_factor)), 
                              (int((x+w) * scale_factor), int((y+h) * scale_factor)), 
                              (0, 0, 255), 2)
                
        # Draw detections
        if isinstance(cc2, np.ndarray) and len(cc2) > 0:
            for pt in cc2:
                cv2.circle(vis_det, (int(pt[0] * scale_factor), int(pt[1] * scale_factor)), 4, (0, 0, 255), -1)
                
        # Draw tracking
        if isinstance(tracked, np.ndarray) and tracked.ndim == 2 and len(tracked) > 0:
            for pt in tracked:
                cv2.drawMarker(vis_det, (int(pt[0] * scale_factor), int(pt[1] * scale_factor)), (0, 255, 0), cv2.MARKER_STAR, 20, 2)
                
        # Draw expected trajectory
        if x_cable is not None and y_cable is not None and len(x_cable) > 0:
            H = vis_det.shape[0]
            px = (x_cable / dx) * scale_factor
            py = (H - 1) - (y_cable / dx) * scale_factor
            pts = np.column_stack((px, py)).astype(np.int32)
            
            # Draw dashed segments
            segment_size = 5
            for start_idx in range(0, len(pts) - 1, segment_size * 2):
                end_idx = min(start_idx + segment_size, len(pts))
                if end_idx > start_idx + 1:
                    cv2.polylines(vis_det, [pts[start_idx:end_idx]], False, (0, 255, 255), 1)
            
        # Draw overlay text
        status = 'TRACKING OK' if flag_OK == 1 else ('HOLD' if flag_OK == 0 else 'MISS')
        color = (0, 255, 0) if flag_OK == 1 else ((0, 170, 255) if flag_OK == 0 else (0, 0, 255))
        
        # Get Nping_mos
        Nping_mos = 15
        if self._cfg and hasattr(self._cfg, 'mosaic'):
            Nping_mos = int(self._cfg.mosaic.Nping_mos)
            
        text_mos = f"Mosaic | iping={iping}~{iping + Nping_mos - 1} | Nping={Nping_mos} | dx={dx:.4f}m"
        
        num_det = len(cc2) if isinstance(cc2, np.ndarray) else 0
        num_track = len(tracked) if isinstance(tracked, np.ndarray) and tracked.ndim == 2 else 0
        text_det = f"Detection | {status} | det={num_det} | track={num_track}"
        
        cv2.putText(vis_son, text_mos, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_det, text_det, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        
        # Handle dimension mismatch
        h1, w1 = vis_son.shape[:2]
        h2, w2 = vis_det.shape[:2]
        if h1 != h2:
            vis_det = cv2.resize(vis_det, (int(w2 * h1 / h2), h1))
            
        combined = np.hstack((vis_son, vis_det))
        self.last_combined = combined
        self.last_det = vis_det
        
        display_img = combined
        display_width = 1400
        scale = display_width / combined.shape[1]
        
        try:
            if getattr(self, '_window_initialized', False) is False:
                cv2.namedWindow("Helios live Viewer", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Helios live Viewer", display_width, int(combined.shape[0] * scale))
                self._window_initialized = True
                print("[SonarViewer] Window initialized")

            cv2.imshow("Helios live Viewer", display_img)
            cv2.waitKey(1)
        except Exception as e:
            print(f"[ERROR] cv2.imshow failed: {e}")
            import traceback
            traceback.print_exc()
            
    def save_last_frame(self, path):
        if hasattr(self, 'last_det') and self.last_det is not None:
            try:
                cv2.imwrite(str(path), self.last_det)
                print(f"[SonarViewer] Saved last visualization frame to {path}")
            except Exception as e:
                print(f"[SonarViewer] Failed to save last frame: {e}")
        else:
            print("[SonarViewer] No frame available to save.")
        
    # Fallback dummy methods
    def add_detection(self, lat, lon):
        pass
        
    def flush_detections(self):
        pass
        
    def add_trajectory(self, lat, lon):
        pass
        
    def save_trajectory_plot(self, out_path):
        pass

    def run(self):
        pass

    def replay(self):
        pass


    def close(self):
        cv2.destroyAllWindows()

def write_kml(path: str, lats, lons, name: str = "cable_detections"):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<kml xmlns="http://www.opengis.net/kml/2.2">\n')
        f.write('<Document>\n')
        f.write(f'  <name>{name}</name>\n')
        for i, (lat, lon) in enumerate(zip(lats, lons)):
            f.write(f'  <Placemark><name>{i}</name>')
            f.write(f'<Point><coordinates>{float(lon):.8f},{float(lat):.8f},0</coordinates></Point>')
            f.write('</Placemark>\n')
        f.write('</Document>\n</kml>\n')

class SonarViewerRealtime(SonarViewer):
    """
    OpenCV-based real-time visualization tool for ROS 2 environment.
    """
    def __init__(self, cfg=None, cable_coords=None, zoom_margin=3.0, flag_map=0):
        super().__init__(cfg=cfg)
        print("[SonarViewerRealtime] Initialized OpenCV-based Realtime Viewer")

def get_ancestor_key(track_id):
    parts = track_id.split('_')
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return track_id

def plot_tracker_results(
        final_world_tracks,
        cfg,
        x_FLS_local,
        y_FLS_local,
        results_log,
        iping_start,
        iping_end,
        time_prefix,
        out_dir,
        x_ref,
        y_ref,
        x_cable_local=None,
        y_cable_local=None,
        cable_coords_npy_path="cable_coords.npy",
        top_n=100,
        group_by_set=False,
        info=None):
    """
    Visualize and save tracker results cleanly in English.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import cv2
    import os
    import codac as cd
    from scipy.interpolate import interp1d
    from blueview_ros.core.utils.geo_converter import GeoConverter
    from pathlib import Path

    if len(final_world_tracks) == 0:
        print("No results to plot.")
        return

    out_dir = Path(out_dir).resolve()

    # Group and filter tracks
    if group_by_set:
        from collections import defaultdict
        grouped = defaultdict(list)
        for track in final_world_tracks:
            label = track[1]
            key = get_ancestor_key(label)
            grouped[key].append(track)
            
        filtered_tracks = []
        for key, group in grouped.items():
            max_p = max(t[4] for t in group)
            for t in group:
                if t[4] == max_p:
                    filtered_tracks.append(t)
        final_world_tracks = filtered_tracks

    # Get top tracks
    final_world_tracks.sort(key=lambda x: (x[4], x[2]), reverse=True)
    top_tracks = final_world_tracks[:top_n]
    best_track = top_tracks[0]
    best_box, best_label, best_consec, _, best_passes = best_track

    # Save ranking table
    meta_header = []
    meta_header.append("=" * 120)
    meta_header.append("   ★ CONFIGURATION METADATA ★")
    meta_header.append("=" * 120)
    try:
        # [tracking]
        meta_header.append(f"   POS_ERR           : {float(getattr(cfg.tracking, 'POS_ERR', 0.0339))}")
        meta_header.append(f"   HDG_ERR_DEG       : {float(getattr(cfg.tracking, 'HDG_ERR_DEG', 0.3795))} deg")
        meta_header.append(f"   RANGE_ERR         : {float(getattr(cfg.tracking, 'RANGE_ERR', 0.006))} m")
        meta_header.append(f"   THETA_ERR_DEG     : {float(getattr(cfg.tracking, 'THETA_ERR_DEG', 0.18))} deg")
        meta_header.append(f"   r_min             : {float(getattr(cfg.tracking, 'r_min', 5.0))} m")
        meta_header.append(f"   r_max             : {float(getattr(cfg.tracking, 'r_max', 10.0))} m")
        meta_header.append(f"   theta_fov_min_deg : {float(getattr(cfg.tracking, 'theta_fov_min_deg', 30.0))} deg")
        meta_header.append(f"   theta_fov_max_deg : {float(getattr(cfg.tracking, 'theta_fov_max_deg', 150.0))} deg")
        
        # [detection]
        meta_header.append(f"   seuil_aires       : {float(getattr(cfg.detection, 'seuil_aires', 200.0))}")
        meta_header.append(f"   val_quantile      : {float(getattr(cfg.detection, 'val_quantile', 0.95))}")
        
        # [mosaic]
        meta_header.append(f"   dist_min_detec    : {float(getattr(cfg.mosaic, 'dist_min_detec', 5.0))} m")
        meta_header.append(f"   dist_max_detec    : {float(getattr(cfg.mosaic, 'dist_max_detec', 10.0))} m")
        meta_header.append(f"   dist_min_sonar    : {float(getattr(cfg.mosaic, 'dist_min_sonar', 3.0))} m")
        meta_header.append(f"   dist_max_sonar    : {float(getattr(cfg.mosaic, 'dist_max_sonar', -1.0))} m")
        meta_header.append(f"   Nping_mos         : {int(getattr(cfg.mosaic, 'Nping_mos', 15))}")
        
        # [navigation]
        meta_header.append(f"   bras_levier       : {float(getattr(cfg.navigation, 'bras_levier', 0.7))} m")
        meta_header.append(f"   delta_cap_FLS     : {float(getattr(cfg.navigation, 'delta_cap_FLS', 10.0))} deg")
        
        # [polar]
        val_theta_ouv = info.theta_ouv if (info is not None and hasattr(info, 'theta_ouv')) else float(getattr(cfg.polar, 'theta_ouv', 130.0))
        val_offset = info.offset if (info is not None and hasattr(info, 'offset')) else float(getattr(cfg.polar, 'offset', 0.2))
        val_range_tot = info.range_tot if (info is not None and hasattr(info, 'range_tot')) else float(getattr(cfg.polar, 'range_tot', 10.0))
        val_dx = info.dx if (info is not None and hasattr(info, 'dx')) else float(getattr(cfg.polar, 'resol', 0.05))

        meta_header.append(f"   theta_ouv         : {val_theta_ouv} deg")
        meta_header.append(f"   offset            : {val_offset} m")
        meta_header.append(f"   range_tot         : {val_range_tot} m")
        meta_header.append(f"   resol (dx)        : {val_dx} m/pixel")

        if info is not None:
            if hasattr(info, 'nbPings'):
                meta_header.append(f"   nbPings           : {info.nbPings}")
            if hasattr(info, 'nbvoies'):
                meta_header.append(f"   nbvoies           : {info.nbvoies}")
            if hasattr(info, 'nbrange'):
                meta_header.append(f"   nbrange           : {info.nbrange}")
    except Exception as e:
        meta_header.append(f"   [Error reading config: {e}]")
    # Calculate track GPS
    try:
        best_track_for_gps = top_tracks[0]
        w_box_gps = best_track_for_gps[0]
        theta_w_gps = float(w_box_gps[0].mid())
        rho_w_gps = float(w_box_gps[1].mid())
        
        gps_x_utm = []
        gps_y_utm = []
        for x_loc in x_FLS_local:
            y_loc = (rho_w_gps - x_loc * np.cos(theta_w_gps)) / np.sin(theta_w_gps)
            gps_x_utm.append(x_loc + x_ref)
            gps_y_utm.append(y_loc + y_ref)
            
        geo_conv = GeoConverter()
        best_lats, best_lons = geo_conv.utm2ll(np.array(gps_x_utm), np.array(gps_y_utm))
        start_lat, start_lon = best_lats[0], best_lons[0]
        end_lat, end_lon = best_lats[-1], best_lons[-1]
        
        meta_header.append("")
        meta_header.append("=" * 120)
        meta_header.append("   ★ BEST TRACK EXTENTS (GPS COORDINATES) ★")
        meta_header.append("=" * 120)
        meta_header.append(f"   First Point (Start) : Lat = {start_lat:.8f}, Lon = {start_lon:.8f}")
        meta_header.append(f"   Last Point (End)    : Lat = {end_lat:.8f}, Lon = {end_lon:.8f}")
        meta_header.append("=" * 120)
    except Exception as e:
        print(f"[Warning] Failed to calculate GPS coordinates for best track: {e}")

    meta_header.append("")
    meta_txt = "\n".join(meta_header)

    ranking_lines = []
    ranking_lines.append("=" * 120)
    if group_by_set:
        ranking_lines.append(f"   ★ SET-BASED FILTERED TOP RANKING (Total Set Tracks: {len(final_world_tracks)}) ★")
    else:
        ranking_lines.append(f"   ★ SURVIVED TRACKS TOP RANKING (Total: {len(final_world_tracks)}) ★")
    ranking_lines.append("=" * 120)
    ranking_lines.append(f"{'Rank':<5} | {'Passes':<6} | {'Consec':<6} | {'theta (deg)':<22} | {'rho (m)':<22} | {'Track ID'}")
    ranking_lines.append("-" * 120)
    for idx, (w_box, label, consec, state, pass_count) in enumerate(top_tracks):
        th_lo = np.rad2deg(w_box[0].lb())
        th_hi = np.rad2deg(w_box[0].ub())
        rh_lo = w_box[1].lb()
        rh_hi = w_box[1].ub()
        theta_str = f"[{th_lo:6.2f}, {th_hi:6.2f}]"
        rho_str   = f"[{rh_lo:6.2f}, {rh_hi:6.2f}]"
        ranking_lines.append(f"#{idx+1:<4} | {pass_count:<6d} | {consec:<6d} | {theta_str:<22} | {rho_str:<22} | {label[:45]}...")
    ranking_lines.append("=" * 120)
 
    ranking_txt = meta_txt + "\n".join(ranking_lines)
 
    if group_by_set:
        txt_path = (out_dir / f"{time_prefix}_interval_cable_ranking_set.txt").resolve()
    else:
        txt_path = (out_dir / f"{time_prefix}_interval_cable_ranking.txt").resolve()
        
    try:
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(ranking_txt)
        print(f"[Save] Saved ranking table to {txt_path}")
    except Exception as e:
        print(f"[Warning] Failed to save ranking table: {e}")

    # Setup rotation
    delta_cap_deg = float(cfg.navigation.delta_cap_FLS)
    rad = np.deg2rad(delta_cap_deg)
    c, s = np.cos(rad), np.sin(rad)

    # Rotate trajectory
    traj_slice = slice(iping_start, iping_end + 1)
    x_FLS_local_sliced = x_FLS_local[traj_slice]
    y_FLS_local_sliced = y_FLS_local[traj_slice]
    
    x_FLS_rot_sliced = x_FLS_local_sliced * c - y_FLS_local_sliced * s
    y_FLS_rot_sliced = x_FLS_local_sliced * s + y_FLS_local_sliced * c

    # Rotate prior cable
    if x_cable_local is not None and y_cable_local is not None:
        x_cable_prior_rot = x_cable_local * c - y_cable_local * s
        y_cable_prior_rot = x_cable_local * s + y_cable_local * c

        pts_cable_rot = np.column_stack([x_cable_prior_rot, y_cable_prior_rot]).astype(np.float32)
        vwx, vwy, wx0, wy0 = cv2.fitLine(pts_cable_rot, cv2.DIST_L2, 0, 0.01, 0.01)
        vwx, vwy = float(vwx[0]), float(vwy[0])
        wx0, wy0 = float(wx0[0]), float(wy0[0])
        aw = -vwy; bhw = vwx; cw = -(aw * wx0 + bhw * wy0)
        theta_cw = np.arctan2(bhw, aw)
        rho_cw   = -cw / np.sqrt(aw**2 + bhw**2)
        while theta_cw < 0:
            theta_cw += np.pi; rho_cw = -rho_cw
        while theta_cw >= np.pi:
            theta_cw -= np.pi; rho_cw = -rho_cw

        cable_prior_norm = cd.IntervalVector(2)
        cable_prior_norm[0] = cd.Interval(theta_cw - np.deg2rad(30.0), theta_cw + np.deg2rad(30.0))
        cable_prior_norm[1] = cd.Interval(rho_cw - 2.0, rho_cw + 2.0)
    else:
        x_cable_prior_rot = None
        y_cable_prior_rot = None
        cable_prior_norm = None

    # Rotate ground truth
    has_gt = False
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        candidates = [
            os.path.join(project_root, "data", cable_coords_npy_path),
            os.path.join(project_root, "Jupyter_Test", cable_coords_npy_path),
            "data/cable_coords.npy",
            cable_coords_npy_path
        ]
        cable_coords = None
        for path_cand in candidates:
            if os.path.exists(path_cand):
                try:
                    cable_coords = np.load(path_cand)
                    break
                except Exception:
                    pass
        
        if cable_coords is not None:
            geo_conv = GeoConverter(cfg)
            cable_coords = cable_coords[np.argsort(cable_coords[:, 1])]

            x_utm_coords, y_utm_coords = [], []
            for lat, lon in cable_coords:
                xu, yu = geo_conv.ll2utm(lat, lon)
                x_utm_coords.append(xu); y_utm_coords.append(yu)
            x_utm_coords = np.array(x_utm_coords)
            y_utm_coords = np.array(y_utm_coords)
            
            x_cable_coords_local = x_utm_coords - x_ref
            y_cable_coords_local = y_utm_coords - y_ref

            t = np.linspace(0, 1, len(x_cable_coords_local))
            t_new = np.linspace(0, 1, 1000)
            x_utm_interp = interp1d(t, x_cable_coords_local)(t_new)
            y_utm_interp = interp1d(t, y_cable_coords_local)(t_new)

            x_gt_interp_rot = x_utm_interp * c - y_utm_interp * s
            y_gt_interp_rot = x_utm_interp * s + y_utm_interp * c
            
            x_gt_orig_rot = x_cable_coords_local * c - y_cable_coords_local * s
            y_gt_orig_rot = x_cable_coords_local * s + y_cable_coords_local * c
            
            has_gt = True
    except Exception as e:
        print(f"[Warning] Failed to load GT cable: {e}")
        has_gt = False

    # Hough Space visualization
    fig1, ax1 = plt.subplots(figsize=(10, 8))

    if cable_prior_norm is not None:
        prior_th_min = np.rad2deg(cable_prior_norm[0].lb())
        prior_th_max = np.rad2deg(cable_prior_norm[0].ub())
        prior_rh_min = cable_prior_norm[1].lb()
        prior_rh_max = cable_prior_norm[1].ub()
        rect_prior = plt.Rectangle(
            (prior_th_min, prior_rh_min),
            prior_th_max - prior_th_min, prior_rh_max - prior_rh_min,
            facecolor='blue', alpha=0.04, edgecolor='blue', linestyle='--', lw=1.5,
            label='Prior Corridor'
        )
        ax1.add_patch(rect_prior)

    if group_by_set:
        # Unique sets
        unique_sets = []
        for t in top_tracks:
            key = get_ancestor_key(t[1])
            if key not in unique_sets:
                unique_sets.append(key)
        
        # Color map
        set_colors = ['red', 'darkorange', 'limegreen', 'dodgerblue', 'blueviolet', 'deeppink', 'gold', 'teal', 'darkgreen', 'navy']
        set_to_color = {}
        for idx, key in enumerate(unique_sets):
            set_to_color[key] = set_colors[idx % len(set_colors)]
            
        plotted_sets = set()
        for rank_idx, (w_box, label, consec, state, pass_count) in enumerate(top_tracks, start=1):
            th_lo = np.rad2deg(w_box[0].lb()) + delta_cap_deg
            th_hi = np.rad2deg(w_box[0].ub()) + delta_cap_deg
            rh_lo = w_box[1].lb()
            rh_hi = w_box[1].ub()
            
            key = get_ancestor_key(label)
            color = set_to_color[key]
            
            # Use larger markers
            is_top_of_set = key not in plotted_sets
            if is_top_of_set:
                marker = '*' if rank_idx == 1 else 's'
                ms = 120 if rank_idx == 1 else 60
                lw = 2.5 if rank_idx == 1 else 1.8
                lbl = f'Set #{unique_sets.index(key)+1} ({key})'
                plotted_sets.add(key)
            else:
                marker = 'o'
                ms = 25
                lw = 1.0
                lbl = ""
                
            ax1.add_patch(plt.Rectangle((th_lo, rh_lo), th_hi - th_lo, rh_hi - rh_lo,
                          facecolor='none', edgecolor=color, linewidth=lw, alpha=0.5))
            ax1.scatter((th_lo + th_hi) / 2.0, (rh_lo + rh_hi) / 2.0,
                        color=color, marker=marker, s=ms, alpha=0.6, zorder=3 if is_top_of_set else 2, label=lbl)
    else:
        plotted_groups = {}
        for rank_idx, (w_box, label, consec, state, pass_count) in enumerate(top_tracks[1:], start=2):
            th_lo = np.rad2deg(w_box[0].lb()) + delta_cap_deg
            th_hi = np.rad2deg(w_box[0].ub()) + delta_cap_deg
            rh_lo = w_box[1].lb()
            rh_hi = w_box[1].ub()
            
            # Color coding
            if rank_idx <= 20:
                group_key = '2-20'
                color = 'darkorange'; lw = 1.3; ms = 25
            elif rank_idx <= 40:
                group_key = '21-40'
                color = 'limegreen'; lw = 1.1; ms = 20
            elif rank_idx <= 60:
                group_key = '41-60'
                color = 'dodgerblue'; lw = 0.9; ms = 15
            elif rank_idx <= 80:
                group_key = '61-80'
                color = 'blueviolet'; lw = 0.8; ms = 12
            else:
                group_key = f'81-{top_n}'
                color = 'gold'; lw = 0.7; ms = 10
                
            lbl = f'Rank {group_key} Tracks' if group_key not in plotted_groups else ""
            plotted_groups[group_key] = True
            
            ax1.add_patch(plt.Rectangle((th_lo, rh_lo), th_hi - th_lo, rh_hi - rh_lo,
                          facecolor='none', edgecolor=color, linewidth=lw, alpha=0.5))
            ax1.scatter((th_lo + th_hi) / 2.0, (rh_lo + rh_hi) / 2.0,
                        color=color, marker='o', s=ms, alpha=0.5, zorder=3, label=lbl)

        b_th_lo = np.rad2deg(best_box[0].lb()) + delta_cap_deg
        b_th_hi = np.rad2deg(best_box[0].ub()) + delta_cap_deg
        b_rh_lo = best_box[1].lb()
        b_rh_hi = best_box[1].ub()
        ax1.add_patch(plt.Rectangle((b_th_lo, b_rh_lo), b_th_hi - b_th_lo, b_rh_hi - b_rh_lo,
                      facecolor='none', edgecolor='red', linewidth=2.5, zorder=4,
                      label=f'Rank 1 Best Track (Passes: {best_passes}, Consec: {best_consec})'))
        ax1.scatter((b_th_lo + b_th_hi) / 2.0, (b_rh_lo + b_rh_hi) / 2.0,
                    color='red', marker='*', s=120, zorder=5, label='Rank 1 Center Point')

    all_thetas = [np.rad2deg(w_box[0].mid()) + delta_cap_deg for w_box, *_ in top_tracks]
    all_rhos   = [w_box[1].mid() for w_box, *_ in top_tracks]
    if cable_prior_norm is not None:
        all_thetas += [prior_th_min, prior_th_max]
        all_rhos   += [prior_rh_min, prior_rh_max]

    ax1.set_xlim(min(all_thetas) - 3, max(all_thetas) + 3)
    ax1.set_ylim(min(all_rhos) - 3,   max(all_rhos) + 3)
    ax1.set_xlabel('theta (deg)', fontsize=11)
    ax1.set_ylabel('rho (m)', fontsize=11)
    ax1.set_title('Hough Space', fontsize=13, weight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=10)

    if group_by_set:
        hough_path = (out_dir / f"{time_prefix}_interval_cable_hough_set.png").resolve()
    else:
        hough_path = (out_dir / f"{time_prefix}_interval_cable_hough.png").resolve()
        
    try:
        plt.savefig(str(hough_path), dpi=150, bbox_inches='tight')
        print(f"[Plot] Saved Hough Space plot to {hough_path}")
    except Exception as e:
        print(f"[Plot] Warning: Could not save Hough plot: {e}")
    finally:
        plt.close(fig1)

    # 2D World Map visualization
    fig2, ax2 = plt.subplots(figsize=(12, 10))

    # Rotate trajectory
    x_FLS_rot = x_FLS_local * c - y_FLS_local * s
    y_FLS_rot = x_FLS_local * s + y_FLS_local * c
    ax2.plot(x_FLS_rot, y_FLS_rot, 'k--', label='USV Trajectory', alpha=0.5, lw=1.2)
    ax2.scatter(x_FLS_rot_sliced[0], y_FLS_rot_sliced[0], c='green', marker='^', s=40, zorder=5, label='Start Point')
    ax2.scatter(x_FLS_rot_sliced[-1], y_FLS_rot_sliced[-1], c='red', marker='v', s=40, zorder=5, label='End Point')

    # Annotate pings
    try:
        for idx in range(0, len(x_FLS_rot), 200):
            x_val, y_val = float(x_FLS_rot[idx]), float(y_FLS_rot[idx])
            if np.isfinite(x_val) and np.isfinite(y_val):
                ax2.scatter(x_FLS_rot[idx], y_FLS_rot[idx], c='black', marker='o', s=15, alpha=0.6)
                ax2.annotate(f"P{idx}", (x_val, y_val),
                             textcoords="offset points", xytext=(5, 5),
                             fontsize=8, color='black', weight='semibold', alpha=0.7)
    except Exception as e:
        print(f"[Plot] Warning: Could not annotate pings: {e}")

    # Active pings
    active_ping_xs = []
    active_ping_ys = []
    for ping_i, log in results_log.items():
        if log.get('det_on', False) and len(log.get('tracks', [])) > 0:
            active_ping_xs.append(x_FLS_local[ping_i])
            active_ping_ys.append(y_FLS_local[ping_i])
    
    if len(active_ping_xs) > 0:
        active_xs_rot = np.array(active_ping_xs) * c - np.array(active_ping_ys) * s
        active_ys_rot = np.array(active_ping_xs) * s + np.array(active_ping_ys) * c
        ax2.scatter(active_xs_rot, active_ys_rot,
                    c='lightgreen', s=20, zorder=3, alpha=0.7,
                    label=f'Active Pings ({len(active_ping_xs)} pings)')

    # Define X range
    x_range = np.linspace(np.min(x_FLS_rot_sliced), np.max(x_FLS_rot_sliced), 200)

    # Plot prior corridor
    if x_cable_local is not None and y_cable_local is not None:
        y_mid_prior = (rho_cw - x_range * np.cos(theta_cw)) / np.sin(theta_cw)
        y_lo_prior  = ((rho_cw - 2.0) - x_range * np.cos(theta_cw)) / np.sin(theta_cw)
        y_hi_prior  = ((rho_cw + 2.0) - x_range * np.cos(theta_cw)) / np.sin(theta_cw)

        # Center line
        ax2.plot(x_range, y_mid_prior, color='red', marker='x', linestyle=':', markevery=10, label='Prior Cable (Center)', alpha=0.8, linewidth=1.0)
        # Boundaries
        ax2.plot(x_range, y_lo_prior, color='red', linestyle='--', label='Prior Corridor (±2m)', alpha=0.6, linewidth=1.0)
        ax2.plot(x_range, y_hi_prior, color='red', linestyle='--', alpha=0.6, linewidth=1.0)

    # Project top tracks
    def get_line_corridor(w_box, x_range):
        theta = w_box[0] + rad
        rho = w_box[1]
        y_lbs, y_ubs, y_mids = [], [], []
        for x in x_range:
            xv = cd.Interval(x, x)
            yv = (rho - xv * cd.cos(theta)) / cd.sin(theta)
            y_lbs.append(yv.lb()); y_ubs.append(yv.ub()); y_mids.append(yv.mid())
        return np.array(y_lbs), np.array(y_ubs), np.array(y_mids)


    if group_by_set:
        # Find top tracks
        set_representatives = []
        seen_sets = set()
        for t in top_tracks:
            key = get_ancestor_key(t[1])
            if key not in seen_sets:
                seen_sets.add(key)
                set_representatives.append((t, key, unique_sets.index(key)+1))
                if len(set_representatives) >= 3:
                    break
        
        # Plot each of the 3 representatives with their corresponding set color
        for rep_track, key, set_num in set_representatives:
            rep_box, label, consec, _, passes = rep_track
            color = set_to_color[key]
            
            y_lo, y_hi, y_mid = get_line_corridor(rep_box, x_range)
            
            ax2.plot(x_range, y_mid, color=color, linestyle='-', lw=2.5, zorder=3,
                     label=f'Set #{set_num} Best Track (Passes: {passes}, Consec: {consec})')
            ax2.fill_between(x_range, y_lo, y_hi, color=color, alpha=0.12,
                             label=f'Set #{set_num} Uncertainty Corridor')
    else:
        other_plotted2 = False
        for _, (w_box, label, consec, state, pass_count) in enumerate(top_tracks[1:10]):
            y_lo, y_hi, y_mid = get_line_corridor(w_box, x_range)
            ax2.plot(x_range, y_mid, 'g-', lw=1.2, alpha=0.5,
                     label='Rank 2-10' if not other_plotted2 else "")
                     
            ax2.fill_between(x_range, y_lo, y_hi, color='limegreen', alpha=0.015)
            other_plotted2 = True
    
        y_lo, y_hi, y_mid = get_line_corridor(best_box, x_range)
        ax2.plot(x_range, y_mid, color='magenta', linestyle='-', lw=2.5, zorder=3,
                 label=f'Rank 1 Best Track (Passes: {best_passes}, Consec: {best_consec})')
                 
        ax2.fill_between(x_range, y_lo, y_hi, color='magenta', alpha=0.15,
                         label='Rank 1 Uncertainty Corridor')

    ax2.set_xlabel('X (m)', fontsize=11)
    ax2.set_ylabel('Y (m)', fontsize=11)
    ax2.set_title('World Map', fontsize=13, weight='bold')
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.set_xlim(np.min(x_FLS_rot) - 10, np.max(x_FLS_rot) + 10)
    ax2.set_ylim(np.min(y_FLS_rot) - 10, np.max(y_FLS_rot) + 10)

    if group_by_set:
        map_path = (out_dir / f"{time_prefix}_interval_cable_map_set.png").resolve()
    else:
        map_path = (out_dir / f"{time_prefix}_interval_cable_map.png").resolve()
        
    try:
        plt.savefig(str(map_path), dpi=150, bbox_inches='tight')
    except Exception as e:
        print(f"[Plot] Warning: Could not save map plot: {e}")
    print(f"[Plot] Saved World Map plot to {map_path}")
    plt.close(fig2)