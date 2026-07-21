# tracking/gradient_tracker.py
import numpy as np
import cv2

def get_pca_direction(xs, ys, dist_fwd):
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if len(pts) < 2:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    mean = pts.mean(axis=0)
    pts_centered = pts - mean
    _, _, vt = np.linalg.svd(pts_centered, full_matrices=False)
    direction = vt[0]
    normal = vt[1]
    if dist_fwd >= 0:
        if normal[1] > 0:
            normal = -normal
    else:
        if normal[1] < 0:
            normal = -normal
    return direction, normal


def compute_cable_score(binary_patch, w_length=0.7, w_thinness=0.3):
    p_bin = (binary_patch > 0)
    col_sums = p_bin.sum(axis=0)  # X열별 수직 두께
    
    active_cols = np.where(col_sums > 0)[0]
    if len(active_cols) < 5:
        return 0.0
        
    # ──────── 🎯 1. 가로 길이 점수 (0.0 ~ 1.0) ────────
    span_x = float(active_cols.max() - active_cols.min())
    score_length = min(span_x / 160.0, 1.0)
    
    # ──────── 🎯 2. 가늘음 융합 점수 (Aspect Ratio + Peak Concentration) ────────
    avg_thickness = float(np.mean(col_sums[active_cols]))
    aspect_ratio = span_x / max(avg_thickness, 1.0)
    score_aspect = min(aspect_ratio / 30.0, 1.0)
    
    peak_val = float(col_sums.max())
    peak_ratio = peak_val / max(avg_thickness, 1e-5)
    score_peak = min(peak_ratio / 3.0, 1.0)
    
    # 두 가늘음 기준의 결합 (Aspect Ratio 50% + Peak Concentration 50%)
    score_thinness = 0.5 * score_aspect + 0.5 * score_peak
    
    # 💡 최종 가중합 케이블 점수 (100점 만점 단위 스케일링)
    final_score = ((w_length * score_length) + (w_thinness * score_thinness)) * 100.0
    return max(final_score, 0.0)


class PolarGradientTracker:
    def __init__(self,
                 cfg=None,
                 border_px=10,
                 ksize=5,
                 grad_percentile=90,
                 min_area=89,
                 r_thresh_margin=1.5,
                 along_margin=1.5,
                 max_miss=3,
                 min_age=5,
                 dir_thresh=0.99,
                 w_length=0.7,
                 w_thinness=0.3,
                 top_k=100):
        
        if cfg is not None and hasattr(cfg, 'gradient_tracking'):
            gt_cfg = cfg.gradient_tracking
            border_px       = int(gt_cfg.get('border_px', border_px))
            ksize           = int(gt_cfg.get('ksize', ksize))
            grad_percentile = float(gt_cfg.get('grad_percentile', grad_percentile))
            min_area        = int(gt_cfg.get('min_area', min_area))
            r_thresh_margin = float(gt_cfg.get('r_thresh_margin', r_thresh_margin))
            along_margin    = float(gt_cfg.get('along_margin', along_margin))
            max_miss        = int(gt_cfg.get('max_miss', max_miss))
            min_age         = int(gt_cfg.get('min_age', min_age))
            dir_thresh      = float(gt_cfg.get('dir_thresh', dir_thresh))
            w_length        = float(gt_cfg.get('w_length', w_length))
            w_thinness      = float(gt_cfg.get('w_thinness', w_thinness))
            top_k           = int(gt_cfg.get('top_k', top_k))

        self.border_px = border_px
        self.ksize = ksize
        self.grad_percentile = grad_percentile
        self.min_area = min_area
        self.r_thresh_margin = r_thresh_margin
        self.along_margin = along_margin
        self.max_miss = max_miss
        self.min_age = min_age
        self.dir_thresh = dir_thresh
        self.w_length = w_length
        self.w_thinness = w_thinness
        self.top_k = top_k

        self.trackers = {}
        self.pending_trackers = {}
        self.top_ranked_list = []
        self.track_id = 0
        self.track_colors = {}
        self.accum_dist = 0.0
        self.global_chapter_history = []
        self.current_chapter_idx = 0
        self.chapter_active = False

        np.random.seed(42)

    def reset_chapter(self, chapter_idx):
        self.current_chapter_idx = chapter_idx
        self.chapter_active = True
        self.trackers = {}
        self.pending_trackers = {}
        self.top_ranked_list = []
        self.accum_dist = 0.0

    def process_ping(self, img_son, img_mask, iping, rov_x=None, rov_y=None, heading_deg=None, prev_nav=None, dx_res=0.01, theta_min_deg=-65.0, theta_max_deg=65.0, r_max_m=10.0):
        cur_H, cur_W = img_son.shape
        ys_mask, _ = np.where(img_mask > 0)
        if len(ys_mask) == 0:
            return [], self.top_ranked_list
        mask_y_min, mask_y_max = int(ys_mask.min()), int(ys_mask.max())

        dist_fwd = -1.0
        dist_sway = 0.0
        dist_px = 50.0
        if prev_nav is not None and rov_x is not None and rov_y is not None and heading_deg is not None:
            prev_x, prev_y = prev_nav['x'], prev_nav['y']
            dx_utm = float(rov_x) - float(prev_x)
            dy_utm = float(rov_y) - float(prev_y)
            cap_rad = np.radians(float(heading_deg))
            dist_fwd = dx_utm * np.sin(cap_rad) + dy_utm * np.cos(cap_rad)
            dist_sway = dx_utm * np.cos(cap_rad) - dy_utm * np.sin(cap_rad)
            dist_total_utm = float(np.hypot(dx_utm, dy_utm))
            dist_px = float(dist_total_utm / dx_res)
            r_thresh = float(dist_px * self.r_thresh_margin)
        else:
            r_thresh = 50.0

        self.accum_dist += dist_px

        img_u8 = cv2.normalize(img_son, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_u8)

        kernel = np.ones((self.border_px * 2 + 1, self.border_px * 2 + 1), np.uint8)
        eroded_mask = cv2.erode(img_mask.astype(np.uint8), kernel, iterations=1)
        img_blur = cv2.GaussianBlur(img_clahe, (5, 5), 0)

        grad_x = cv2.Sobel(img_blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=self.ksize)
        grad_y = cv2.Sobel(img_blur.astype(np.float32), cv2.CV_32F, 0, 1, ksize=self.ksize)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        valid_grad = grad_mag[eroded_mask > 0]
        if len(valid_grad) == 0:
            return [], self.top_ranked_list

        thresh_grad = np.percentile(valid_grad, self.grad_percentile)
        grad_mask_b = ((grad_mag > thresh_grad) & (eroded_mask > 0)).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(grad_mask_b, connectivity=8)

        current_blobs = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_area:
                continue
            x0, y0, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            crop = labels[y0:y0+bh, x0:x0+bw]
            ys_local, xs_local = np.where(crop == i)
            xs, ys = xs_local + x0, ys_local + y0
            cx, cy = float(np.mean(xs)), float(np.mean(ys))

            # Dynamic Polar (r, theta) -> Sonar Cartesian -> World UTM
            r_meter = (cy / float(cur_H)) * float(r_max_m)
            theta_rad = np.radians(float(theta_min_deg) + (cx / float(cur_W)) * float(theta_max_deg - theta_min_deg))
            x_s, y_s = r_meter * np.sin(theta_rad), r_meter * np.cos(theta_rad)

            if rov_x is not None and rov_y is not None and heading_deg is not None:
                ang_rad = np.radians(90.0 - float(heading_deg))
                w_cx = rov_x + (y_s * np.cos(ang_rad) + x_s * np.sin(ang_rad))
                w_cy = rov_y + (y_s * np.sin(ang_rad) - x_s * np.cos(ang_rad))
            else:
                w_cx, w_cy = x_s, y_s

            cur_length = float(xs.max() - xs.min()) if len(xs) > 1 else 1.0
            direction, normal = get_pca_direction(xs, ys, dist_fwd)
            current_blobs.append({
                'cx': cx, 'cy': cy, 'world_cx': w_cx, 'world_cy': w_cy,
                'xs': xs, 'ys': ys, 'length': cur_length,
                'direction': direction, 'normal': normal, 'matched_tids': []
            })

        dead_tids = [tid for tid, trk in self.trackers.items() if trk['miss'] > self.max_miss]
        for tid in dead_tids:
            trk = self.trackers.pop(tid)
            if trk['age'] >= self.min_age:
                score = self._evaluate_tracker_score(trk)
                if score > 0:
                    self.top_ranked_list.append((score, tid, trk))
                    self.top_ranked_list.sort(key=lambda x: x[0], reverse=True)
                    if len(self.top_ranked_list) > self.top_k:
                        self.top_ranked_list = self.top_ranked_list[:self.top_k]

        theta_ouv_rad = np.radians(float(theta_max_deg - theta_min_deg))
        matched_tids = set()
        for blob in current_blobs:
            for tid, trk in self.trackers.items():
                # 🎯 Polar Motion Prediction (pred_cx, pred_cy)
                d_cy = (dist_fwd / float(dx_res)) if dist_fwd != -1.0 else 0.0
                r_trk = max((trk['cy'] / float(cur_H)) * float(r_max_m), 1.0)
                d_theta = dist_sway / r_trk
                d_cx = (d_theta / theta_ouv_rad) * float(cur_W)

                pred_cx = trk['cx'] - d_cx
                pred_cy = trk['cy'] + d_cy

                diff = np.array([blob['cx'] - pred_cx, blob['cy'] - pred_cy])
                d_along = abs(float(diff @ trk['direction']))
                d_normal = abs(float(diff @ trk['normal']))
                along_ok = (d_along <= blob['length'] * self.along_margin)
                normal_ok = (d_normal <= r_thresh)
                cos_sim = abs(float(blob['direction'] @ trk['direction']))
                dir_ok = (cos_sim >= self.dir_thresh)
                if along_ok and normal_ok and dir_ok:
                    blob['matched_tids'].append(tid)

        ping_updated_trackers = set()
        for blob in current_blobs:
            if len(blob['matched_tids']) > 0:
                for tid in blob['matched_tids']:
                    trk = self.trackers[tid]
                    trk['history'].append({
                        'xs': blob['xs'], 'ys': blob['ys'], 'iping': iping,
                        'blob_cx': blob['cx'], 'blob_cy': blob['cy'],
                        'world_cx': blob['world_cx'], 'world_cy': blob['world_cy']
                    })
                    trk['cx'], trk['cy'] = blob['cx'], blob['cy']
                    trk['direction'], trk['normal'] = blob['direction'], blob['normal']
                    if tid not in ping_updated_trackers:
                        trk['age'] += 1
                        ping_updated_trackers.add(tid)
                    trk['miss'] = 0
                    trk['last_length'] = blob['length']
                    trk['max_length'] = max(trk['max_length'], blob['length'])
                    matched_tids.add(tid)
            else:
                self.trackers[self.track_id] = {
                    'cx': blob['cx'], 'cy': blob['cy'],
                    'direction': blob['direction'], 'normal': blob['normal'],
                    'age': 1, 'miss': 0,
                    'last_length': blob['length'], 'max_length': blob['length'],
                    'history': [{
                        'xs': blob['xs'], 'ys': blob['ys'], 'iping': iping,
                        'blob_cx': blob['cx'], 'blob_cy': blob['cy'],
                        'world_cx': blob['world_cx'], 'world_cy': blob['world_cy']
                    }]
                }
                self.track_colors[self.track_id] = tuple(np.random.rand(3).tolist())
                self.track_id += 1

        for tid in self.trackers:
            if tid not in matched_tids:
                self.trackers[tid]['miss'] += 1
                normal = self.trackers[tid]['normal']
                self.trackers[tid]['cx'] += dist_px * normal[0]
                self.trackers[tid]['cy'] += dist_px * normal[1]

        return current_blobs, self.top_ranked_list

    def _evaluate_tracker_score(self, trk):
        if trk['age'] < self.min_age:
            return 0.0

        tpl_h, tpl_w = 160, 160
        binary_patch = np.zeros((tpl_h, tpl_w), dtype=np.float32)
        base_x, base_y = tpl_w // 2, tpl_h // 2
        
        for hist in trk['history']:
            dx_off = base_x - int(hist['blob_cx'])
            dy_off = base_y - int(hist['blob_cy'])
            ys_p = np.clip(hist['ys'] + dy_off, 0, tpl_h - 1)
            xs_p = np.clip(hist['xs'] + dx_off, 0, tpl_w - 1)
            binary_patch[ys_p, xs_p] = 1.0

        return compute_cable_score(binary_patch, w_length=self.w_length, w_thinness=self.w_thinness)

    def finalize_chapter(self, top_n_chapter=10):
        all_candidates = list(self.top_ranked_list)
        
        # Evaluate remaining active trackers
        for tid, trk in list(self.trackers.items()):
            if trk['age'] >= self.min_age:
                score = self._evaluate_tracker_score(trk)
                if score > 0:
                    all_candidates.append((score, tid, trk))

        all_candidates.sort(key=lambda x: x[0], reverse=True)

        chapter_top = []
        seen_tids = set()
        for score, tid, trk in all_candidates:
            if tid not in seen_tids:
                seen_tids.add(tid)
                chapter_top.append({
                    'chapter_idx': self.current_chapter_idx,
                    'score': score,
                    'tid': tid,
                    'age': trk['age'],
                    'max_length': trk['max_length'],
                    'history': trk['history'],
                    'color': self.track_colors.get(tid, (0.5, 0.5, 0.5))
                })
                if len(chapter_top) >= top_n_chapter:
                    break

        self.global_chapter_history.extend(chapter_top)
        self.chapter_active = False
        return chapter_top
