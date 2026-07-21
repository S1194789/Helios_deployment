# visualization/gradient_viewer.py
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Custom sand colormap from sand3.mat
def get_sand_colormap():
    try:
        from config import config_path
        import scipy.io
        import os
        sand_path = config_path("data/sand3.mat")
        if os.path.exists(sand_path):
            mat = scipy.io.loadmat(sand_path)
            for key, val in mat.items():
                if not key.startswith('_') and isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[1] == 3:
                    lut_rgb = np.clip(val, 0, 1) * 255.0
                    lut_bgr = lut_rgb[:, ::-1] # RGB to BGR
                    return lut_bgr.astype(np.uint8)
    except Exception as e:
        print(f"[GradientViewer] Warning: Could not load sand3.mat ({e}), using default fallback")

    # 256-color LUT fallback
    t = np.linspace(0, 1, 256)
    r = np.clip(1.5 * t, 0, 1)
    g = np.clip(1.2 * t**1.2, 0, 1)
    b = np.clip(0.8 * t**2.0, 0, 1)
    cmap = np.stack([b, g, r], axis=1) * 255.0
    return cmap.astype(np.uint8)


class GradientViewer:
    def __init__(self, window_name="Polar Gradient Tracker Live", vmin=0, vmax=255, n_cols_grid=10, n_rows_grid=10):
        self.window_name = window_name
        self.vmin = vmin
        self.vmax = vmax
        self.n_cols_grid = n_cols_grid
        self.n_rows_grid = n_rows_grid
        self.sand_lut = get_sand_colormap()
        self.window_initialized = False

    def get_color_u8(self, color):
        if isinstance(color, tuple) or isinstance(color, list):
            return tuple((np.array(color[:3]) * 255).astype(np.uint8).tolist())
        return (128, 128, 128)

    def render_frame(self, img_son, current_blobs, top_ranked_list, track_colors, chapter_idx=0, iping=0, det_on=True):
        cur_H, cur_W = img_son.shape

        # Robust percentile scaling for high-contrast polar display
        p_min, p_max = np.percentile(img_son, (1, 99.5))
        if p_max > p_min:
            img_u8 = np.clip((img_son - p_min) / (p_max - p_min) * 255.0, 0, 255).astype(np.uint8)
        else:
            img_u8 = np.zeros_like(img_son, dtype=np.uint8)
        panel1 = self.sand_lut[img_u8]

        if det_on:
            cv2.putText(panel1, f"Chapter #{chapter_idx} | Ping #{iping}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        else:
            text = f"[DET OFF] Ping #{iping}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
            text_x = max((cur_W - text_w) // 2, 5)
            text_y = max((cur_H + text_h) // 2, 15)
            cv2.putText(panel1, text, (text_x, text_y), font, scale, (0, 0, 255), thickness)

        # Panel 2: Live Blob Detection & Color Tracks
        panel2 = np.ones((cur_H, cur_W, 3), dtype=np.uint8) * 255
        for blob in current_blobs:
            tid = blob['matched_tids'][0] if len(blob['matched_tids']) > 0 else None
            color = track_colors.get(tid, (0.7, 0.7, 0.7))
            ys_clip = np.clip(blob['ys'], 0, cur_H - 1)
            xs_clip = np.clip(blob['xs'], 0, cur_W - 1)
            panel2[ys_clip, xs_clip] = self.get_color_u8(color)

        # Panel 3: Top Ranked Tracks 10x10 Grid (1.5x Width for Optimal Performance)
        panel3_W = int(cur_W * 1.5)
        panel3 = np.ones((cur_H, panel3_W, 3), dtype=np.uint8) * 255
        cell_w, cell_h = panel3_W // self.n_cols_grid, cur_H // self.n_rows_grid

        for rank_idx, (score, tid, trk) in enumerate(top_ranked_list[:self.n_cols_grid * self.n_rows_grid]):
            col, row = rank_idx % self.n_cols_grid, rank_idx // self.n_cols_grid
            if row >= self.n_rows_grid:
                break

            x_min_cell, x_max_cell = col * cell_w, (col + 1) * cell_w - 1
            y_min_cell, y_max_cell = row * cell_h, (row + 1) * cell_h - 1
            base_x, base_y = col * cell_w + cell_w // 2, row * cell_h + cell_h // 2
            n_hist = len(trk['history'])

            for k, hist in enumerate(trk['history']):
                t_val = k / max(n_hist - 1, 1)
                c_jet = (int((1 - t_val) * 255), 100, int(t_val * 255))
                dx_off = base_x - int(hist['blob_cx'])
                dy_off = base_y - int(hist['blob_cy'])
                ys_p = np.clip(hist['ys'] + dy_off, y_min_cell, y_max_cell)
                xs_p = np.clip(hist['xs'] + dx_off, x_min_cell, x_max_cell)
                panel3[ys_p, xs_p] = c_jet

            cv2.putText(panel3, f"#{rank_idx+1}", (col * cell_w + 3, row * cell_h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
            cv2.putText(panel3, f"s={score:.0f} a={trk['age']}", (col * cell_w + 3, row * cell_h + 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 0), 1)
            cv2.line(panel3, (col * cell_w, 0), (col * cell_w, cur_H), (200, 200, 200), 1)
            cv2.line(panel3, (0, row * cell_h), (panel3_W, row * cell_h), (200, 200, 200), 1)

        combined = np.hstack([panel1, panel2, panel3])
        return combined

    def show(self, combined, wait_ms=1):
        if not self.window_initialized:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1400, 560)
            self.window_initialized = True

        cv2.imshow(self.window_name, combined)
        key = cv2.waitKey(wait_ms) & 0xFF
        return key

    def close(self):
        try:
            cv2.destroyWindow(self.window_name)
        except Exception:
            pass


def plot_gradient_world_map(global_chapter_history, cable_coords=None, out_png_path='gradient_world_map.png', geo=None, x_FLS=None, y_FLS=None, flag_plot_gt_coords=0):
    fig, ax = plt.subplots(figsize=(12, 10))

    # Gather extent of detected tracks and ROV trajectory
    all_xs = []
    all_ys = []
    if x_FLS is not None and y_FLS is not None and len(x_FLS) > 0:
        all_xs.extend(x_FLS)
        all_ys.extend(y_FLS)

    for item in global_chapter_history:
        for h in item.get('history', []):
            if 'world_cx' in h and 'world_cy' in h:
                all_xs.append(h['world_cx'])
                all_ys.append(h['world_cy'])

    if len(all_xs) > 0 and len(all_ys) > 0:
        margin = 25.0
        x_min, x_max = float(np.min(all_xs)) - margin, float(np.max(all_xs)) + margin
        y_min, y_max = float(np.min(all_ys)) - margin, float(np.max(all_ys)) + margin
    else:
        x_min, x_max, y_min, y_max = None, None, None, None

    # A. Cable Ground Truth Line (Red Dashed) - Cropped to Trajectory Extent
    if flag_plot_gt_coords == 1:
        import os
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        core_dir = os.path.dirname(curr_dir)
        candidates = [
            os.path.join(core_dir, "data", "cable_coords.npy"),
            os.path.join(core_dir, "Jupyter_Test", "cable_coords.npy"),
            "data/cable_coords.npy",
            "cable_coords.npy"
        ]
        for path_cand in candidates:
            if os.path.exists(path_cand):
                try:
                    loaded_gt = np.load(path_cand)
                    if loaded_gt is not None and len(loaded_gt) > 0:
                        cable_coords = loaded_gt
                        break
                except Exception as e:
                    print(f"[plot_gradient_world_map] Warning loading {path_cand}: {e}")

    if cable_coords is not None and len(cable_coords) > 0:
        cable_arr = np.array(cable_coords)
        c_lats, c_lons = cable_arr[:, 0], cable_arr[:, 1]
        if geo is not None:
            c_xs, c_ys = geo.ll2utm(c_lats, c_lons)
        else:
            c_xs, c_ys = c_lons, c_lats

        # Filter GT line/points to strictly match trajectory bounding box
        if x_min is not None and y_min is not None:
            pad = 5.0
            clip_xmin, clip_xmax = x_min - pad, x_max + pad
            clip_ymin, clip_ymax = y_min - pad, y_max + pad

            if flag_plot_gt_coords == 1:
                gt_mask = (c_xs >= clip_xmin) & (c_xs <= clip_xmax) & (c_ys >= clip_ymin) & (c_ys <= clip_ymax)
                if np.any(gt_mask):
                    c_xs, c_ys = c_xs[gt_mask], c_ys[gt_mask]
            else:
                if len(c_xs) >= 2:
                    t_orig = np.linspace(0, 1, len(c_xs))
                    t_dense = np.linspace(0, 1, 1000)
                    c_xs_dense = np.interp(t_dense, t_orig, c_xs)
                    c_ys_dense = np.interp(t_dense, t_orig, c_ys)
                    gt_mask = (c_xs_dense >= clip_xmin) & (c_xs_dense <= clip_xmax) & (c_ys_dense >= clip_ymax if False else (c_ys_dense >= clip_ymin) & (c_ys_dense <= clip_ymax))
                    if np.any(gt_mask):
                        c_xs, c_ys = c_xs_dense[gt_mask], c_ys_dense[gt_mask]

        if flag_plot_gt_coords == 1:
            ax.scatter(c_xs, c_ys, color='red', marker='x', s=35, linewidths=1.5, label='Cable GT Coords (x)', zorder=6)
        else:
            ax.plot(c_xs, c_ys, color='red', linestyle='--', linewidth=2.5, label='Cable Ground Truth', zorder=5)

    # B. ROV Trajectory Line (Gray Dotted)
    if x_FLS is not None and y_FLS is not None and len(x_FLS) > 0:
        ax.plot(x_FLS, y_FLS, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='ROV Trajectory', zorder=1)

    # C. Top Track Centroid Dots Scatter Plot
    if len(global_chapter_history) > 0:
        for idx, item in enumerate(global_chapter_history):
            ch_idx = item['chapter_idx']
            score = item['score']
            history = item['history']
            
            w_xs = [h['world_cx'] for h in history if 'world_cx' in h]
            w_ys = [h['world_cy'] for h in history if 'world_cy' in h]

            if len(w_xs) == 0:
                continue

            rank = idx + 1
            if rank <= 10:
                ax.scatter(w_xs, w_ys, s=30, alpha=0.9, label=f'Rank #{rank} (Ch#{ch_idx}, s={score:.0f})', zorder=4)
            else:
                ax.scatter(w_xs, w_ys, color='dodgerblue', s=10, alpha=0.3, zorder=3)

    if x_min is not None and y_min is not None:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    ax.set_title(f'Top Cable Centroid Dots vs Cable Ground Truth (UTM)\nTotal Extracted Top Tracks: {len(global_chapter_history)}', fontsize=14, pad=12)
    ax.set_xlabel('UTM Easting X (m)', fontsize=12)
    ax.set_ylabel('UTM Northing Y (m)', fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.axis('equal')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.ticklabel_format(useOffset=False, style='plain')

    plt.tight_layout()
    plt.savefig(out_png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[World Map Saved] {out_png_path}")
