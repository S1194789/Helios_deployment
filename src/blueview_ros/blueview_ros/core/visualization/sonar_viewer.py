# visualization/sonar_viewer.py

import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from blueview_ros.core.config import ConfigLoader, config_path
try:
    import contextily as ctx
    from pyproj import Transformer
    HAS_CTX = True
except ImportError:
    HAS_CTX = False
    print("[SonarViewer] contextily or pyproj not installed — map panel disabled.")

SAND_MAT_PATH = config_path("data/sand3.mat")

def load_sand_cmap(path=None):
    if path is None: path = SAND_MAT_PATH
    mat = scipy.io.loadmat(path)
    for key, val in mat.items():
        if key.startswith('_'):
            continue
        if isinstance(val, np.ndarray) and val.ndim == 2 and val.shape[1] == 3:
            return LinearSegmentedColormap.from_list('sand3', np.clip(val, 0, 1))
    raise ValueError("sand3 colormap not found")


class SonarViewer:

    def __init__(self, cable_coords=None, title="Sonar Cable Detection", zoom_margin=3.0, flag_map = 0):
        cfg = ConfigLoader().cfg
        self.Nping_mos = int(cfg.mosaic.Nping_mos)
        self.sand_path = config_path(cfg.visualization.sand_mat_path or "data/sand3.mat")
        self.cmap   = load_sand_cmap(self.sand_path)
        self.frames = []
        self.flag_map = flag_map
        self.cable_coords = cable_coords or []
        self.zoom_margin  = zoom_margin
        self.detections   = []
        self.rov_track    = []

        if HAS_CTX:
            self.transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

        self.cable_xy = []
        if self.cable_coords and HAS_CTX:
            for c in self.cable_coords:
                x, y = self.transformer.transform(c[1], c[0])
                self.cable_xy.append((x, y))

        self.map_bounds = self.calc_map_bounds()
        if flag_map == 1:
            plt.ion()
            self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(1, 3, figsize=(24, 8))
            self.draw_map(self.ax3)
        else:
            plt.ion()
            self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(16, 8))
        self.fig.patch.set_facecolor('#0d1117')
        self.fig.suptitle(title, fontsize=15, color='#58a6ff', fontweight='bold')
        plt.tight_layout(pad=2.0)
        self.draw_loading()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.1)
        print("[SonarViewer] initialized")

    # ------------------------------------------------------------------ #
    # map bounds calculation
    # ------------------------------------------------------------------ #

    def calc_map_bounds(self):
        if not self.cable_xy:
            if HAS_CTX:
                cx, cy = self.transformer.transform(-4.5036, 48.4921)
            else:
                cx, cy = 0, 0
            delta = 300
            return (cx - delta, cy - delta, cx + delta, cy + delta)
        xs = [p[0] for p in self.cable_xy]
        ys = [p[1] for p in self.cable_xy]
        cx = (max(xs) + min(xs)) / 2
        cy = (max(ys) + min(ys)) / 2
        half_w = max((max(xs) - min(xs)) * self.zoom_margin / 2, 50)
        half_h = max((max(ys) - min(ys)) * self.zoom_margin / 2, 50)
        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def ll_to_xy(self, lat, lon):
        if HAS_CTX:
            return self.transformer.transform(lon, lat)
        return lon, lat

    # ------------------------------------------------------------------ #
    # loading screen
    # ------------------------------------------------------------------ #

    def draw_loading(self):
        if self.flag_map == 1:
            for ax, label in zip(
                (self.ax1, self.ax2, self.ax3),
                ('Sonar Image', 'Detection', 'Map')
            ):
                ax.set_facecolor('#161b22')
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor('#30363d')
                ax.text(0.5, 0.5, f'[ {label} ]\nWaiting for data...',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=12, color='#8b949e')
        else:
            for ax, label in zip(
                (self.ax1, self.ax2),
                ('Sonar Image', 'Detection')
            ):
                ax.set_facecolor('#161b22')
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor('#30363d')
                ax.text(0.5, 0.5, f'[ {label} ]\nWaiting for data...',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=12, color='#8b949e')

    # ------------------------------------------------------------------ #
    # sonar + detection panel (ax1, ax2) — existing _draw 그대로
    # ------------------------------------------------------------------ #

    def draw(self, r, ax1, ax2):
       
        Nping_mos = int(self.Nping_mos) 
        ax1.clear()
        ax2.clear()

        img_son = r.get('img_son_display')
        img_det = r.get('img_det_display')
        cc2     = r.get('cc2')
        bb2     = r.get('bb2')
        tracked = r.get('tracked')
        flag_OK = r.get('flag_OK', -1)
        iping   = r.get('iping', 0)
        idetec  = r.get('idetec', 0)
        ddmin   = r.get('ddmin', 0.0)
        diff_dd = r.get('diff_ddmin', 0.0)
        x_cable = r.get('x_cable_img')
        y_cable = r.get('y_cable_img')
        dx      = r.get('dx', 1.0)
        vmin, vmax = 0, 3000

        if img_son is not None:
            ax1.imshow(img_son, cmap=self.cmap, vmin=vmin, vmax=vmax)
            ax1.set_xlim(0, img_son.shape[1])
            ax1.set_ylim(img_son.shape[0], 0)
       

        if img_det is not None:
            ax2.imshow(img_det, cmap=self.cmap, vmin=vmin, vmax=vmax)
            ax2.set_xlim(0, img_det.shape[1])
            ax2.set_ylim(img_det.shape[0], 0)

        flag_str = {1: 'TRACKING ✓', 0: 'HOLD', -1: 'MISS ✗'}.get(flag_OK, '?')
        status_color = '#00ff00' if flag_OK == 1 else ('#ffaa00' if flag_OK == 0 else '#ff4444')
        ax1.set_title(f"Mosaic  | Nping={Nping_mos} iping={iping}~{iping+Nping_mos-1} dx={dx:.4f}m", fontsize=11,color='yellow')
        ax2.set_title(
            f"Detection  | flag = {flag_OK} track={len(tracked) if tracked is not None else 0}",
            fontsize=11, color=status_color
        )

        if isinstance(bb2, np.ndarray) and len(bb2) > 0:
            for x, y, w, h in bb2:
                ax2.add_patch(patches.Rectangle(
                    (x, y), w, h, linewidth=1, edgecolor='#ff4444', facecolor='none', alpha=0.8
                ))
        if isinstance(cc2, np.ndarray) and len(cc2) > 0:
            ax2.scatter(cc2[:, 0], cc2[:, 1], c='#ff4444', s=20,
                        edgecolors='white', linewidth=0.5, label=f'detected {len(cc2)}')
        if isinstance(tracked, np.ndarray) and tracked.ndim == 2 and len(tracked) > 0:
            ax2.scatter(tracked[:, 0], tracked[:, 1], c='#00ff00', s=100, marker='*',
                        edgecolors='white', linewidth=0.5, label=f'tracked {len(tracked)}')
        if x_cable is not None and y_cable is not None and len(x_cable) > 0:
            H = img_son.shape[0] if img_son is not None else (
                img_det.shape[0] if img_det is not None else 1)
            px = x_cable / dx
            py = (H - 1) - (y_cable / dx)
            ax2.plot(px, py, color='#ffff00', linestyle='--',
                     linewidth=1.2, alpha=0.6, label='expected cable')

        handles, labels = ax2.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            leg = ax2.legend(by_label.values(), by_label.keys(), loc='upper right',
                             fontsize=8, framealpha=0.3, facecolor='#0d1117', labelcolor='white')
            leg.get_frame().set_edgecolor('#30363d')

    # ------------------------------------------------------------------ #
    # map panel (ax3) 
    # ------------------------------------------------------------------ #

    def draw_map(self, ax3):
        ax3.clear()
        ax3.set_facecolor('#161b22')
        for spine in ax3.spines.values():
            spine.set_edgecolor('#30363d')

        xmin, ymin, xmax, ymax = self.map_bounds
        ax3.set_xlim(xmin, xmax)
        ax3.set_ylim(ymin, ymax)

        if HAS_CTX:
            try:
                ctx.add_basemap(
                    ax3,
                    crs="EPSG:3857",
                    source=ctx.providers.Esri.WorldImagery,
                    zoom="auto",
                    attribution=False,
                )
            except Exception as e:
                print(f"[SonarViewer] basemap load failed: {e}")
                ax3.set_facecolor('#1a2a3a')

        if len(self.cable_xy) >= 2:
            xs = [p[0] for p in self.cable_xy]
            ys = [p[1] for p in self.cable_xy]
            ax3.plot(xs, ys, color='#ffff00', linewidth=2.5,
                     alpha=0.85, zorder=5, label='Expected Cable')
            for i, (x, y) in enumerate(self.cable_xy):
                ax3.scatter(x, y, c='#ffff00', s=80, zorder=6,
                            edgecolors='white', linewidth=0.8)
                ax3.annotate(f' {chr(65+i)}', (x, y), color='#ffff00',
                             fontsize=9, fontweight='bold', zorder=7)

        if len(self.rov_track) >= 2:
            rxs = [p[0] for p in self.rov_track]
            rys = [p[1] for p in self.rov_track]
            ax3.plot(rxs, rys, color='#4488ff', linewidth=1.2,
                     alpha=0.5, linestyle='--', zorder=4, label='ROV Track')

        if self.detections:
            dxs = [p[0] for p in self.detections]
            dys = [p[1] for p in self.detections]
            if len(self.detections) >= 2:
                ax3.plot(dxs, dys, color='#00ff88', linewidth=1.0,
                         alpha=0.6, zorder=7)
            ax3.scatter(dxs, dys, c='#00ff88', s=60, marker='*',
                        edgecolors='white', linewidth=0.5, zorder=8,
                        label=f'Detected ({len(self.detections)})')
            ax3.scatter(dxs[-1], dys[-1], c='#ff4444', s=120, marker='*',
                        edgecolors='white', linewidth=1.0, zorder=9,
                        label='Latest')

        ax3.set_title(f"Map  |  {len(self.detections)} detections",
                      fontsize=10, color='#58a6ff')
        ax3.tick_params(colors='#8b949e', labelsize=7)

        handles, labels = ax3.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            leg = ax3.legend(by_label.values(), by_label.keys(), loc='upper right',
                             fontsize=8, framealpha=0.4,
                             facecolor='#0d1117', labelcolor='white')
            leg.get_frame().set_edgecolor('#30363d')
         

    # ------------------------------------------------------------------ #
    # sonar update
    # ------------------------------------------------------------------ #
    
        
    def update(self, result_dict: dict):
        self.frames.append(result_dict)
        self.draw(result_dict, self.ax1, self.ax2)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def add_detection(self, lat: float, lon: float):
        if self.flag_map == 0:
            return
        x, y = self.ll_to_xy(lat, lon)
        self.detections.append((x, y))
        self.ax3.scatter(x, y, c='#00ff88', s=60, marker='*',
                        edgecolors='white', linewidth=0.5, zorder=8)
        if len(self.detections) >= 2:
            dxs = [p[0] for p in self.detections[-2:]]
            dys = [p[1] for p in self.detections[-2:]]
            self.ax3.plot(dxs, dys, color='#00ff88',
                        linewidth=1.0, alpha=0.6, zorder=7)

    def flush_detections(self):
        if self.flag_map == 0:
            return
        self.ax3.figure.canvas.draw_idle()
        self.fig.canvas.flush_events()
        

    # ------------------------------------------------------------------ #
    # replay
    # ------------------------------------------------------------------ #

    def replay(self):
        if not self.frames:
            print("[SonarViewer] No frames to replay.")
            return

        plt.ioff()
        total = len(self.frames)
        idx   = [0]

        self.fig.suptitle("Sonar Cable Detection — Replay  (← → slide  |  q quit)", fontsize=13)

        def draw_replay(i):
            if self.flag_map == 1:
                self.draw(self.frames[i], self.ax1, self.ax2)
                self.draw_map(self.ax3)
            else:
                self.draw(self.frames[i], self.ax1, self.ax2)
            self.fig.canvas.draw()

        def on_key(event):
            if event.key in ('right', 'd'):
                idx[0] = min(idx[0] + 1, total - 1)
            elif event.key in ('left', 'a'):
                idx[0] = max(idx[0] - 1, 0)
            elif event.key == 'q':
                plt.close(self.fig)
                return
            draw_replay(idx[0])

        self.fig.canvas.mpl_connect('key_press_event', on_key)
        draw_replay(0)
        print(f"[SonarViewer] {total} frames  |  ← → slide  q quit")
        plt.show(block=True)

    def close(self):
        print("[SonarViewer] finished")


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
    realtime ROS 2 environment dedicated viewer.
    """
    def __init__(self, cable_coords=None, zoom_margin=3.0, flag_map=0):
        super().__init__(cable_coords=cable_coords, zoom_margin=zoom_margin, flag_map=flag_map)
        self.flag_map = flag_map
        self.fig.suptitle("Sonar Cable Detection — Realtime", fontsize=15,
                            color='#ffcc00', fontweight='bold')
        self.init_draw = False
        print("[SonarViewerRealtime] initialized")

    def update(self, result_dict: dict):
        if self.init_draw:
            return
        self.init_draw = True
        try:
            self.draw(result_dict, self.ax1, self.ax2)
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            
        finally:
            self.init_draw = False