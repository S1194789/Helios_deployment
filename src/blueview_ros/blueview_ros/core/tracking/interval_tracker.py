# tracking/interval_tracker.py

import os
import numpy as np
import cv2
import codac as cd
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# RTK Group Mean     - Position: 0.0339 m, Heading: 0.3795 deg
# Non-RTK Group Mean - Position: 0.4993 m, Heading: 0.4125 deg
# ─── Constant error thresholds ───
POS_ERR   = 0.4993
HDG_ERR   = np.deg2rad(0.4125)
RANGE_ERR = 0.006
THETA_ERR = np.deg2rad(0.18)
# 1.3cm = 0.013 (0.54 inch) 0.6cm  = 0.006(0.25 inch)
# --- Coordinate Transformations ---

def world_box_to_fls(box_world, x_usv, y_usv, psi_usv):
    """World → FLS (GNSS based)."""
    theta_w = box_world[0]
    rho_w   = box_world[1]

    theta = theta_w + psi_usv
    theta_mid = float(theta.mid())
    offset = float(x_usv * np.cos(float(theta_w.mid())) +
                  y_usv * np.sin(float(theta_w.mid())))
    rho = rho_w - offset

    while theta_mid < 0:
        theta = theta + np.pi
        rho = -rho
        theta_mid += np.pi
    while theta_mid >= np.pi:
        theta = theta - np.pi
        rho = -rho
        theta_mid -= np.pi

    b = cd.IntervalVector(2)
    b[0] = theta
    b[1] = rho
    return b


def fls_box_to_world(box_fls, x_usv, y_usv, psi_usv, depth=1.8):
    """FLS → World (depth correction)."""
    rho_diag = box_fls[1]
    rho_mid  = abs(float(rho_diag.mid()))

    if rho_mid > depth:
        factor = np.sqrt(max(0.0, 1.0 - (depth / rho_mid) ** 2))
        rho_horiz = rho_diag * float(factor)
    else:
        rho_horiz = rho_diag

    theta_w_mid = float(box_fls[0].mid()) - psi_usv
    theta_w_rad = float(box_fls[0].rad())
    rho_w = rho_horiz + float(x_usv * np.cos(theta_w_mid) +
                              y_usv * np.sin(theta_w_mid))

    while theta_w_mid >= np.pi:
        theta_w_mid -= np.pi
        rho_w = -rho_w
    while theta_w_mid < 0:
        theta_w_mid += np.pi
        rho_w = -rho_w

    b = cd.IntervalVector(2)
    b[0] = cd.Interval(theta_w_mid - theta_w_rad,
                       theta_w_mid + theta_w_rad)
    b[1] = rho_w
    return b


def predict_fls_to_fls(box_fls, dx, dy, d_psi, pos_err=POS_ERR, hdg_err=HDG_ERR):
    """FLS → FLS prediction with error intervals, theta normalization and no inflation."""
    Dx   = cd.Interval(dx - 2 * pos_err, dx + 2 * pos_err)
    Dy   = cd.Interval(dy - 2 * pos_err, dy + 2 * pos_err)
    Dpsi = cd.Interval(d_psi - 2 * hdg_err, d_psi + 2 * hdg_err)

    theta_mid = float(box_fls[0].mid())
    cos_theta = np.cos(theta_mid)
    sin_theta = np.sin(theta_mid)

    pred = cd.IntervalVector(2)
    pred[0] = box_fls[0] + Dpsi
    pred[1] = box_fls[1] - (Dx * cos_theta + Dy * sin_theta)

    # Normalize predicted theta to [0, pi] and flip rho if theta shifts by pi
    p_theta_mid = float(pred[0].mid())
    while p_theta_mid < 0:
        pred[0] = pred[0] + np.pi
        pred[1] = -pred[1]
        p_theta_mid += np.pi
    while p_theta_mid >= np.pi:
        pred[0] = pred[0] - np.pi
        pred[1] = -pred[1]
        p_theta_mid -= np.pi

    return pred





# --- FLS-Only Continuous Tracker ---

def run_continuous_tracker(
        iping_start,
        iping_end,
        cfg,
        info,
        nav_result,
        cap_ROV,
        pipeline,
        detector,
        src,
        pas=1,
        unmatched_only=False,
        verbose=False,
        viewer=None):
    """
    FLS-only continuous tracker.
    """
    # --- Initialization ---
    tracks           = []
    candidate_tracks = []
    history          = []
    results_log      = {}

    x_FLS_local = nav_result.x_FLS - nav_result.x_FLS[0]
    y_FLS_local = nav_result.y_FLS - nav_result.y_FLS[0]
    delta_cap_FLS = float(cfg.navigation.delta_cap_FLS)
    seuil_aires   = float(cfg.detection.seuil_aires)

    # Dynamic Interval Tracker Error & FOV Parameters
    pos_err   = float(getattr(cfg.tracking, 'POS_ERR', 0.0339))
    hdg_err   = np.deg2rad(float(getattr(cfg.tracking, 'HDG_ERR_DEG', 0.3795)))
    range_err = float(getattr(cfg.tracking, 'RANGE_ERR', 0.006))
    theta_err = np.deg2rad(float(getattr(cfg.tracking, 'THETA_ERR_DEG', 0.18)))

    r_min = float(getattr(cfg.tracking, 'r_min', cfg.mosaic.dist_min_detec))
    r_max = float(getattr(cfg.tracking, 'r_max', float(cfg.mosaic.dist_max_detec) - 1.0))
    
    if hasattr(cfg.tracking, 'theta_fov_min_deg'):
        theta_fov_min = np.deg2rad(float(cfg.tracking.theta_fov_min_deg))
    else:
        FOV_DEG = float(cfg.polar.theta_ouv) / 2.0
        theta_fov_min = np.deg2rad(90.0 - FOV_DEG + 10.0)

    if hasattr(cfg.tracking, 'theta_fov_max_deg'):
        theta_fov_max = np.deg2rad(float(cfg.tracking.theta_fov_max_deg))
    else:
        FOV_DEG = float(cfg.polar.theta_ouv) / 2.0
        theta_fov_max = np.deg2rad(90.0 + FOV_DEG - 10.0)

    fov_box = cd.IntervalVector([cd.Interval(theta_fov_min, theta_fov_max),
                                 cd.Interval(r_min, r_max)])
    N_mos = int(cfg.mosaic.Nping_mos)

    # USV Heading
    if int(cfg.mosaic.flag_rotate_cable) == 1:
        psi_usv = np.deg2rad(-90.0 + nav_result.cap_cable + cap_ROV - delta_cap_FLS)
    else:
        psi_usv = np.deg2rad(-(-cap_ROV + delta_cap_FLS))

    # Cable prior setup
    pts_cable = np.column_stack([nav_result.x_utm_cable - nav_result.x_FLS[0],
                                 nav_result.y_utm_cable - nav_result.y_FLS[0]]).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts_cable, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = float(vx[0]), float(vy[0])
    x0, y0 = float(x0[0]), float(y0[0])
    aw = -vy
    bhw = vx
    cw = -(aw * x0 + bhw * y0)
    theta_cw = np.arctan2(bhw, aw)
    rho_cw   = -cw / np.sqrt(aw**2 + bhw**2)
    while theta_cw < 0:
        theta_cw += np.pi
        rho_cw = -rho_cw
    while theta_cw >= np.pi:
        theta_cw -= np.pi
        rho_cw = -rho_cw

    cable_uncertainty = float(getattr(cfg.tracking, 'cable_uncertainty', 2.0))
    cable_prior = cd.IntervalVector(2)
    cable_prior[0] = cd.Interval(theta_cw - np.deg2rad(30.0), theta_cw + np.deg2rad(30.0))
    cable_prior[1] = cd.Interval(rho_cw - cable_uncertainty, rho_cw + cable_uncertainty)

    # --- Initialize observation buffers ---
    img_FLS_tout = None
    img_FLS_mask_tout = None
    last_processed_ping = None

    x_prev   = x_FLS_local[iping_start]
    y_prev   = y_FLS_local[iping_start]
    psi_prev = psi_usv[iping_start]

    det_active_prev = None

    print(f"\n=== Continuous Tracker  pings [{iping_start} ~ {iping_end}] ===")

    # --- Main loop ---
    for i in range(iping_start, iping_end, pas):

        x_cur, y_cur, psi_cur = (x_FLS_local[i],
                                 y_FLS_local[i],
                                 psi_usv[i])

        # --- Evaluate DET ON/OFF ---
        cable_prior_fls = world_box_to_fls(cable_prior, x_cur, y_cur, psi_cur)
        if int(cfg.mosaic.flag_rotate_cable) == 1:
            psi_usv_unrot = np.deg2rad(cap_ROV[i] - delta_cap_FLS)
            cable_prior_fls_unrot = world_box_to_fls(cable_prior, x_cur, y_cur, psi_usv_unrot)
            det_on = not (cable_prior_fls_unrot & fov_box).is_empty()
        else:
            det_on = not (cable_prior_fls & fov_box).is_empty()

        # --- Handle DET transition ---
        if det_on != det_active_prev:
            if det_on:
                print(f"   >>> [DET ON ] Sonar detection active (matching started)")
            else:
                print(f"   >>> [DET OFF] Sonar detection inactive: {len(tracks)} tracks frozen")
            det_active_prev = det_on

        # --- Load observations & prior gating ---
        img_display = apex_col = apex_row = psi_val = None
        img_son_disp = cc2 = bb2 = None
        obs_clean = []
        if det_on:
            need_init = (img_FLS_tout is None or 
                         img_FLS_mask_tout is None or 
                         last_processed_ping is None or 
                         i != last_processed_ping + pas)
            
            if need_init:
                img_FLS_tout, img_FLS_mask_tout = pipeline.init_run(i, cap_ROV, info)
            else:
                if pas == 1:
                    for iii in range(N_mos - 1):
                        img_FLS_tout[iii]      = img_FLS_tout[iii + 1]
                        img_FLS_mask_tout[iii] = img_FLS_mask_tout[iii + 1]
                else:
                    for iii in range(N_mos - pas):
                        img_FLS_tout[iii]      = img_FLS_tout[iii + pas]
                        img_FLS_mask_tout[iii] = img_FLS_mask_tout[iii + pas]
            
            (img_det_display_tmp, img_det_mask_tmp, img_son_display_tmp,
             img_FLS_tout, img_FLS_mask_tout,
             _, _, _, apex_col_mean, apex_row_mean,
             _, _, _, _, _, _) = pipeline.update(
                img_FLS_tout, img_FLS_mask_tout,
                i, i + N_mos - 1,
                nav_result.depx_cum, nav_result.depy_cum,
                cap_ROV, nav_result.cap_cable, info)
            
            cc2, bb2, C_maxi, c_test, seuil = detector.detect(img_son_display_tmp, img_det_mask_tmp)
            
            kernel = np.ones((5, 5), np.uint8)
            eroded_mask = cv2.erode((img_det_mask_tmp > 0).astype(np.uint8), kernel, iterations=10)
            imbincorr_tgt = (c_test > seuil) & (eroded_mask > 0)
            
            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                imbincorr_tgt.astype(np.uint8), connectivity=8)
            valid_idx = np.where(stats[1:, cv2.CC_STAT_AREA] > seuil_aires)[0] + 1
            
            contours = []
            for idx in valid_idx:
                comp = (labels == idx).astype(np.uint8)
                cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
                    contours.append((cnts[0], idx))
                    
            if int(cfg.mosaic.flag_rotate_cable) == 1:
                psi_val_obs = np.deg2rad(-90.0 + nav_result.cap_cable + cap_ROV[i] - delta_cap_FLS)
            else:
                psi_val_obs = np.deg2rad(-(-cap_ROV[i] + delta_cap_FLS))
                
            obs_list = []
            for cnt, idx in contours:
                pts = cnt.reshape(-1, 2).astype(np.float32)
                if len(pts) < 2:
                    continue
                
                pts_en = np.empty_like(pts)
                pts_en[:, 0] = (pts[:, 0] - apex_col_mean) * info.dx
                pts_en[:, 1] = -(pts[:, 1] - apex_row_mean) * info.dx
                
                pts_fls = np.empty_like(pts_en)
                pts_fls[:, 0] = pts_en[:, 0] * np.cos(psi_val_obs) - pts_en[:, 1] * np.sin(psi_val_obs)
                pts_fls[:, 1] = pts_en[:, 0] * np.sin(psi_val_obs) + pts_en[:, 1] * np.cos(psi_val_obs)
                
                vx, vy, x0, y0 = cv2.fitLine(pts_fls, cv2.DIST_L2, 0, 0.01, 0.01)
                vx, vy = float(vx[0]), float(vy[0])
                x0, y0 = float(x0[0]), float(y0[0])
                
                a = -vy
                b = vx
                c = -(a * x0 + b * y0)
                
                theta_init = np.arctan2(b, a)
                rho_init   = -c / np.sqrt(a**2 + b**2)
                
                if rho_init < 0:
                    rho_init = -rho_init
                    theta_init += np.pi
                theta_init = (theta_init + 2 * np.pi) % (2 * np.pi)
                
                box = cd.IntervalVector(2)
                box[0] = cd.Interval(theta_init - theta_err, theta_init + theta_err)
                box[1] = cd.Interval(rho_init - range_err, rho_init + range_err)
                
                obs_list.append({
                    'box'   : box,
                    'theta' : theta_init,
                    'rho'   : rho_init,
                    'idx'   : idx,
                    'cnt'   : cnt
                })

            img_display, apex_col, apex_row, psi_val = (
                img_det_display_tmp, apex_col_mean, apex_row_mean, psi_val_obs)
            img_son_disp = img_son_display_tmp

            for item in obs_list:
                if (item['box'] & cable_prior_fls).is_empty():
                    continue
                obs_clean.append({
                    'box'   : item['box'],
                    'label' : f"Blob_{item['idx']}",
                    'area'  : cv2.contourArea(item['cnt']),
                    'cnt'   : item['cnt'],
                    'theta' : item['theta'],
                    'rho'   : item['rho'],
                })

            cable_visible = len(obs_clean) > 0
            # print(f"ping {i:4d} | DET=ON  | "
            #       f"hough={'YES✓' if cable_visible else 'NO✗'} | "
            #       f"obs_in_prior={len(obs_clean)}")
            
            last_processed_ping = i
        else:
            # print(f"ping {i:4d} | DET=OFF |")
            pass

        # --- First ping initialization ---
        if i == iping_start:
            if det_on and obs_clean:
                for ob in obs_clean:
                    tracks.append((ob['box'], f"P{i}_{ob['label']}", 1, 'active', None, 0))
                print(f"   -> Init: {len(tracks)} tracks created")

            results_log[i] = {
                'ping': i, 
                'det_on': det_on,
                'tracks': [None] * len(tracks),
            }
            x_prev, y_prev, psi_prev = x_cur, y_cur, psi_cur
            continue

        # --- Calculate motion delta ---
        dE    = x_cur - x_prev
        dN    = y_cur - y_prev
        d_psi = np.arctan2(np.sin(psi_cur - psi_prev),
                           np.cos(psi_cur - psi_prev))
        dx_local = dE * np.cos(psi_prev) - dN * np.sin(psi_prev)
        dy_local = dE * np.sin(psi_prev) + dN * np.cos(psi_prev)

        # --- Predict and associate ---
        new_tracks      = []
        preds_log       = []
        matched_list    = []
        dropped_list    = []
        candidate_new   = []
        any_pred_in_fov = False

        if det_on:
            matched_obs_indices = set()

            for box, label, consec, state, freeze_pose, pc in tracks:
                if state == 'active':
                    pred = predict_fls_to_fls(box, dx_local, dy_local, d_psi, pos_err, hdg_err)
                else: # state == 'frozen'
                    xf, yf, psif = freeze_pose
                    dE_accum = x_cur - xf
                    dN_accum = y_cur - yf
                    d_psi_accum = np.arctan2(np.sin(psi_cur - psif),
                                             np.cos(psi_cur - psif))
                    dx_accum = dE_accum * np.cos(psif) - dN_accum * np.sin(psif)
                    dy_accum = dE_accum * np.sin(psif) + dN_accum * np.cos(psif)
                    
                    pred = predict_fls_to_fls(box, dx_accum, dy_accum, d_psi_accum, pos_err, hdg_err)
                
                preds_log.append(pred)

                pred_in_fov = not (pred & fov_box).is_empty()
                if pred_in_fov:
                    any_pred_in_fov = True

                if pred_in_fov:
                    children = []
                    for k, ob in enumerate(obs_clean):
                        inter = pred & ob['box']
                        if not inter.is_empty():
                            children.append((inter,
                                             f"{label}_{ob['label']}",
                                             consec + 1, 'active', None, pc))
                            matched_list.append(f"{label}→{ob['label']}")
                            matched_obs_indices.add(k)
                    if children:
                        new_tracks.extend(children)
                    else:
                        if pc + 1 >= 3:
                            candidate_new.append((pred, label, consec, 'frozen', (x_cur, y_cur, psi_cur), pc + 1))
                        else:
                            dropped_list.append(label)
                else:
                    if state == 'active':
                        new_tracks.append((box, label, consec, 'frozen', (x_prev, y_prev, psi_prev), pc + 1))
                    else:
                        new_tracks.append((box, label, consec, 'frozen', freeze_pose, pc))

            # Create new tracks for unmatched observations
            for k, ob in enumerate(obs_clean):
                if unmatched_only and k in matched_obs_indices:
                    continue
                new_tracks.append((ob['box'], f"P{i}_{ob['label']}", 1, 'active', None, 0))

        else:
            for box, label, consec, state, freeze_pose, pc in tracks:
                if state == 'active':
                    new_tracks.append((box, label, consec, 'frozen', (x_prev, y_prev, psi_prev), pc + 1))
                else:
                    new_tracks.append((box, label, consec, 'frozen', freeze_pose, pc))

        # --- Deduplication ---
        dedup = {}
        for box, label, consec, state, freeze_pose, pc in new_tracks:
            key = str(box)
            if key not in dedup or consec > dedup[key][2]:
                dedup[key] = (box, label, consec, state, freeze_pose, pc)
        tracks = list(dedup.values())

        candidate_tracks.extend(candidate_new)

        # --- Update state and log ---
        x_prev, y_prev, psi_prev = x_cur, y_cur, psi_cur
        history.append((i, len(tracks), det_on))
        results_log[i] = {
            'ping': i, 
            'det_on': det_on,
            'tracks': [None] * len(tracks),
        }

        # --- Update real-time viewer ---
        if det_on and viewer is not None:
            try:
                from utils.geo_converter import GeoConverter
                geo = GeoConverter(cfg)
                
                tracked_pts = []
                for k in matched_obs_indices:
                    cnt = obs_clean[k]['cnt']
                    mean_pt = cnt.reshape(-1, 2).mean(axis=0)
                    tracked_pts.append(mean_pt)
                tracked_arr = np.array(tracked_pts) if tracked_pts else None

                # Expected cable trajectory
                y_utm_img = np.linspace(-img_son_disp.shape[0]/2.0, img_son_disp.shape[0]/2.0, img_son_disp.shape[0]) * info.dx + float(nav_result.y_FLS[i])
                x_utm_img = np.linspace(-img_son_disp.shape[1]/2.0, img_son_disp.shape[1]/2.0, img_son_disp.shape[1]) * info.dx + float(nav_result.x_FLS[i])
                
                ind_cable, x_cable_img, y_cable_img = geo.get_cable_img(
                    nav_result.x_utm_cable, nav_result.y_utm_cable, x_utm_img, y_utm_img
                )

                viewer.update({
                    'img_son_display' : img_son_disp.copy(),
                    'img_det_display' : img_display.copy(),
                    'cc2'        : cc2,
                    'bb2'        : bb2,
                    'tracked'    : tracked_arr,
                    'flag_OK'    : 1 if len(tracked_pts) > 0 else 0,
                    'iping'      : i,
                    'dx'         : info.dx,
                    'x_cable_img': x_cable_img,
                    'y_cable_img': y_cable_img,
                })
            except Exception as e:
                pass

        if verbose:
            if tracks:
                n_active = sum(1 for _, _, _, s, _, _ in tracks if s == 'active')
                n_frozen = sum(1 for _, _, _, s, _, _ in tracks if s == 'frozen')
                print(f"   active={len(tracks)} (active={n_active} frozen={n_frozen}) | matched={len(matched_list)} | "
                      f"drop={len(dropped_list)} | cand={len(candidate_new)}")
            else:
                print(f"   eliminated.")
        else:
            if i % 100 == 0 or i == iping_end - pas:
                print(f"   ping {i:4d} | active={len(tracks)}")

    # --- Transform FLS tracks to World coordinates ---
    final_world_tracks = []
    for box, label, consec, state, freeze_pose, pc in tracks:
        if state == 'active':
            w_box = fls_box_to_world(box, x_prev, y_prev, psi_prev, depth=1.8)
            pc += 1
        else: # frozen
            xf, yf, psif = freeze_pose
            w_box = fls_box_to_world(box, xf, yf, psif, depth=1.8)
        final_world_tracks.append((w_box, label, consec, 'world', pc))

    candidate_world = []
    for box, label, consec, state, freeze_pose, pc in candidate_tracks:
        if state == 'active':
            w_box = fls_box_to_world(box, x_prev, y_prev, psi_prev, depth=1.8)
            pc += 1
        else: # frozen
            xf, yf, psif = freeze_pose
            w_box = fls_box_to_world(box, xf, yf, psif, depth=1.8)
        candidate_world.append((w_box, label, consec, 'world', pc))

    return final_world_tracks, candidate_world, results_log, history


class IntervalTrackerOnline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self.candidate_tracks = []
        self.x_prev = None
        self.y_prev = None
        self.psi_prev = None
        self.det_active_prev = None
        
        # Load error parameters
        self.pos_err   = float(getattr(cfg.tracking, 'POS_ERR', 0.0339))
        self.hdg_err   = np.deg2rad(float(getattr(cfg.tracking, 'HDG_ERR_DEG', 0.3795)))
        self.range_err = float(getattr(cfg.tracking, 'RANGE_ERR', 0.006))
        self.theta_err = np.deg2rad(float(getattr(cfg.tracking, 'THETA_ERR_DEG', 0.18)))

        self.r_min = float(getattr(cfg.tracking, 'r_min', cfg.mosaic.dist_min_detec))
        self.r_max = float(getattr(cfg.tracking, 'r_max', float(cfg.mosaic.dist_max_detec) - 1.0))
        
        if hasattr(cfg.tracking, 'theta_fov_min_deg'):
            self.theta_fov_min = np.deg2rad(float(cfg.tracking.theta_fov_min_deg))
        else:
            FOV_DEG = float(cfg.polar.theta_ouv) / 2.0
            self.theta_fov_min = np.deg2rad(90.0 - FOV_DEG + 10.0)

        if hasattr(cfg.tracking, 'theta_fov_max_deg'):
            self.theta_fov_max = np.deg2rad(float(cfg.tracking.theta_fov_max_deg))
        else:
            FOV_DEG = float(cfg.polar.theta_ouv) / 2.0
            self.theta_fov_max = np.deg2rad(90.0 + FOV_DEG - 10.0)

        self.fov_box = cd.IntervalVector([cd.Interval(self.theta_fov_min, self.theta_fov_max),
                                          cd.Interval(self.r_min, self.r_max)])
        self.prior_initialized = False

    def init_prior(self, x_ref, y_ref, geo, nav_proc):
        latlons = np.array(self.cfg.navigation.latlonCable)
        xs, ys = geo.ll2utm(latlons[:, 0], latlons[:, 1])
        pts_cable = np.column_stack([xs - x_ref, ys - y_ref]).astype(np.float32)
        
        vx, vy, x0, y0 = cv2.fitLine(pts_cable, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy = float(vx[0]), float(vy[0])
        x0, y0 = float(x0[0]), float(y0[0])
        aw = -vy
        bhw = vx
        cw = -(aw * x0 + bhw * y0)
        theta_cw = np.arctan2(bhw, aw)
        rho_cw   = -cw / np.sqrt(aw**2 + bhw**2)
        while theta_cw < 0:
            theta_cw += np.pi
            rho_cw = -rho_cw
        while theta_cw >= np.pi:
            theta_cw -= np.pi
            rho_cw = -rho_cw

        cable_uncertainty = float(getattr(self.cfg.tracking, 'cable_uncertainty', 2.0))
        self.cable_prior = cd.IntervalVector(2)
        self.cable_prior[0] = cd.Interval(theta_cw - np.deg2rad(30.0), theta_cw + np.deg2rad(30.0))
        self.cable_prior[1] = cd.Interval(rho_cw - cable_uncertainty, rho_cw + cable_uncertainty)
        self.prior_initialized = True

    def update(self, iping, x_cur, y_cur, psi_cur, img_det_mask, img_son_display, c_test, seuil, detector, info, geo, nav_proc, apex_col_mean, apex_row_mean):
        if not self.prior_initialized:
            self.first_x_FLS = x_cur
            self.first_y_FLS = y_cur
            self.init_prior(x_cur, y_cur, geo, nav_proc)

        x_local = x_cur - self.first_x_FLS
        y_local = y_cur - self.first_y_FLS

        # Compute psi_tracking and psi_rot based on flag_rotate_cable
        flag_rotate = int(self.cfg.mosaic.flag_rotate_cable)
        if flag_rotate == 1:
            cap_cable = nav_proc._cap_cable(np.array(self.cfg.navigation.latlonCable))
            alpha = np.deg2rad(-90.0 + cap_cable)
            psi_tracking = psi_cur - alpha
            psi_rot = psi_tracking - alpha
        else:
            psi_tracking = psi_cur
            psi_rot = psi_cur

        cable_prior_fls = world_box_to_fls(self.cable_prior, x_local, y_local, psi_tracking)
        det_on = not (cable_prior_fls & self.fov_box).is_empty()

        if det_on != self.det_active_prev:
            if det_on:
                print(f"   >>> [DET ON ] Sonar detection active (matching started)")
            else:
                print(f"   >>> [DET OFF] Sonar detection inactive: {len(self.tracks)} tracks frozen")
            self.det_active_prev = det_on

        obs_clean = []
        cc2, bb2 = np.zeros((0, 2)), np.zeros((0, 4))
        if det_on:
            cc2, bb2, C_maxi, _, _ = detector.detect(img_son_display, img_det_mask)
            
            seuil_aires = float(self.cfg.detection.seuil_aires)
            kernel = np.ones((5, 5), np.uint8)
            eroded_mask = cv2.erode((img_det_mask > 0).astype(np.uint8), kernel, iterations=10)
            imbincorr_tgt = (c_test > seuil) & (eroded_mask > 0)
            
            n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                imbincorr_tgt.astype(np.uint8), connectivity=8)
            valid_idx = np.where(stats[1:, cv2.CC_STAT_AREA] > seuil_aires)[0] + 1
            
            contours = []
            for idx in valid_idx:
                comp = (labels == idx).astype(np.uint8)
                cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
                    contours.append((cnts[0], idx))
                    
            obs_list = []
            for cnt, idx in contours:
                pts = cnt.reshape(-1, 2).astype(np.float32)
                if len(pts) < 2:
                    continue
                
                pts_en = np.empty_like(pts)
                pts_en[:, 0] = (pts[:, 0] - apex_col_mean) * info.dx
                pts_en[:, 1] = -(pts[:, 1] - apex_row_mean) * info.dx
                
                pts_fls = np.empty_like(pts_en)
                pts_fls[:, 0] = pts_en[:, 0] * np.cos(psi_rot) - pts_en[:, 1] * np.sin(psi_rot)
                pts_fls[:, 1] = pts_en[:, 0] * np.sin(psi_rot) + pts_en[:, 1] * np.cos(psi_rot)
                
                vx, vy, x0, y0 = cv2.fitLine(pts_fls, cv2.DIST_L2, 0, 0.01, 0.01)
                vx, vy = float(vx[0]), float(vy[0])
                x0, y0 = float(x0[0]), float(y0[0])
                
                a = -vy
                b = vx
                c = -(a * x0 + b * y0)
                
                theta_init = np.arctan2(b, a)
                rho_init   = -c / np.sqrt(a**2 + b**2)
                
                if rho_init < 0:
                    rho_init = -rho_init
                    theta_init += np.pi
                theta_init = (theta_init + 2 * np.pi) % (2 * np.pi)
                
                box = cd.IntervalVector(2)
                box[0] = cd.Interval(theta_init - self.theta_err, theta_init + self.theta_err)
                box[1] = cd.Interval(rho_init - self.range_err, rho_init + self.range_err)
                
                obs_list.append({
                    'box'   : box,
                    'theta' : theta_init,
                    'rho'   : rho_init,
                    'idx'   : idx,
                    'cnt'   : cnt
                })

            for item in obs_list:
                if (item['box'] & cable_prior_fls).is_empty():
                    continue
                obs_clean.append({
                    'box'   : item['box'],
                    'label' : f"Blob_{item['idx']}",
                    'area'  : cv2.contourArea(item['cnt']),
                    'cnt'   : item['cnt'],
                    'theta' : item['theta'],
                    'rho'   : item['rho'],
                })

        if self.x_prev is None:
            if det_on and obs_clean:
                for ob in obs_clean:
                    self.tracks.append((ob['box'], f"P{iping}_{ob['label']}", 1, 'active', None, 0))
            self.x_prev, self.y_prev, self.psi_prev = x_local, y_local, psi_tracking
            
            tracked_pts = []
            if det_on:
                for ob in obs_clean:
                    mean_pt = ob['cnt'].reshape(-1, 2).mean(axis=0)
                    tracked_pts.append(mean_pt)
            tracked_arr = np.array(tracked_pts) if tracked_pts else None
            return cc2, bb2, tracked_arr, det_on

        dE    = x_local - self.x_prev
        dN    = y_local - self.y_prev
        d_psi = np.arctan2(np.sin(psi_tracking - self.psi_prev),
                           np.cos(psi_tracking - self.psi_prev))
        dx_local = dE * np.cos(self.psi_prev) - dN * np.sin(self.psi_prev)
        dy_local = dE * np.sin(self.psi_prev) + dN * np.cos(self.psi_prev)

        new_tracks      = []
        preds_log       = []
        matched_list    = []
        dropped_list    = []
        candidate_new   = []
        any_pred_in_fov = False

        if det_on:
            matched_obs_indices = set()

            for box, label, consec, state, freeze_pose, pc in self.tracks:
                if state == 'active':
                    pred = predict_fls_to_fls(box, dx_local, dy_local, d_psi, self.pos_err, self.hdg_err)
                else:
                    xf, yf, psif = freeze_pose
                    dE_accum = x_local - xf
                    dN_accum = y_local - yf
                    d_psi_accum = np.arctan2(np.sin(psi_tracking - psif),
                                             np.cos(psi_tracking - psif))
                    dx_accum = dE_accum * np.cos(psif) - dN_accum * np.sin(psif)
                    dy_accum = dE_accum * np.sin(psif) + dN_accum * np.cos(psif)
                    pred = predict_fls_to_fls(box, dx_accum, dy_accum, d_psi_accum, self.pos_err, self.hdg_err)
                
                preds_log.append(pred)
                pred_in_fov = not (pred & self.fov_box).is_empty()
                if pred_in_fov:
                    any_pred_in_fov = True

                if pred_in_fov:
                    children = []
                    for k, ob in enumerate(obs_clean):
                        inter = pred & ob['box']
                        if not inter.is_empty():
                            children.append((inter,
                                             f"{label}_{ob['label']}",
                                             consec + 1, 'active', None, pc))
                            matched_list.append(f"{label}→{ob['label']}")
                            matched_obs_indices.add(k)
                    if children:
                        new_tracks.extend(children)
                    else:
                        if pc + 1 >= 3:
                            candidate_new.append((pred, label, consec, 'frozen', (x_local, y_local, psi_tracking), pc + 1))
                        else:
                            dropped_list.append(label)
                else:
                    if state == 'active':
                        new_tracks.append((box, label, consec, 'frozen', (self.x_prev, self.y_prev, self.psi_prev), pc + 1))
                    else:
                        new_tracks.append((box, label, consec, 'frozen', freeze_pose, pc))

            for k, ob in enumerate(obs_clean):
                if k in matched_obs_indices:
                    continue
                new_tracks.append((ob['box'], f"P{iping}_{ob['label']}", 1, 'active', None, 0))

        else:
            for box, label, consec, state, freeze_pose, pc in self.tracks:
                if state == 'active':
                    new_tracks.append((box, label, consec, 'frozen', (self.x_prev, self.y_prev, self.psi_prev), pc + 1))
                else:
                    new_tracks.append((box, label, consec, 'frozen', freeze_pose, pc))

        dedup = {}
        for box, label, consec, state, freeze_pose, pc in new_tracks:
            key = str(box)
            if key not in dedup or consec > dedup[key][2]:
                dedup[key] = (box, label, consec, state, freeze_pose, pc)
        self.tracks = list(dedup.values())
        self.candidate_tracks.extend(candidate_new)

        self.x_prev, self.y_prev, self.psi_prev = x_local, y_local, psi_tracking

        tracked_pts = []
        if det_on:
            for k in matched_obs_indices:
                cnt = obs_clean[k]['cnt']
                mean_pt = cnt.reshape(-1, 2).mean(axis=0)
                tracked_pts.append(mean_pt)
        tracked_arr = np.array(tracked_pts) if tracked_pts else None

        return cc2, bb2, tracked_arr, det_on

    def get_final_results(self):
        final_world_tracks = []
        for box, label, consec, state, freeze_pose, pc in self.tracks:
            if state == 'active':
                w_box = fls_box_to_world(box, self.x_prev, self.y_prev, self.psi_prev, depth=1.8)
                pc += 1
            else:
                xf, yf, psif = freeze_pose
                w_box = fls_box_to_world(box, xf, yf, psif, depth=1.8)
            final_world_tracks.append((w_box, label, consec, 'world', pc))

        candidate_world = []
        for box, label, consec, state, freeze_pose, pc in self.candidate_tracks:
            if state == 'active':
                w_box = fls_box_to_world(box, self.x_prev, self.y_prev, self.psi_prev, depth=1.8)
                pc += 1
            else:
                xf, yf, psif = freeze_pose
                w_box = fls_box_to_world(box, xf, yf, psif, depth=1.8)
            candidate_world.append((w_box, label, consec, 'world', pc))

        return final_world_tracks, candidate_world



