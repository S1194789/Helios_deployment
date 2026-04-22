# visualization/geo_map_viewer.py


import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import contextily as ctx
    from pyproj import Transformer
    HAS_CTX = True
except ImportError:
    HAS_CTX = False
    print("[GeoMapViewer] contextily or pyproj not installed.")


class GeoMapViewer:
    def __init__(
        self,
        cable_coords: list = None,
        title: str = "Cable Detection Map",
        zoom_margin: float = 3.0,   # cable bbox zoom margin
    ):
        self._cable_coords  = cable_coords or []
        self._title         = title
        self._zoom_margin   = zoom_margin
        self._detections    = []   # [(lat, lon), ...]
        self._rov_track     = []

    
        if HAS_CTX:
            self._transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        
        self._cable_xy = []
        if self._cable_coords and HAS_CTX:
            for c in self._cable_coords:
                x, y = self._transformer.transform(c[1], c[0])  # lon, lat
                self._cable_xy.append((x, y))

        self._bounds = self._calc_bounds()


        plt.ion()
        self._fig, self._ax = plt.subplots(1, 1, figsize=(8, 8))
        self._fig.patch.set_facecolor('#0d1117')
        self._fig.suptitle(title, fontsize=12, color='#58a6ff', fontweight='bold')
        plt.tight_layout()

        self._draw()
        print("[GeoMapViewer] initialized")

    # ------------------------------------------------------------------ #

    def _calc_bounds(self):
        if not self._cable_xy:
            cx, cy = self._transformer.transform(-4.5036, 48.4921) if HAS_CTX else (0, 0)
            delta = 300  # 300m
            return (cx - delta, cy - delta, cx + delta, cy + delta)

        xs = [p[0] for p in self._cable_xy]
        ys = [p[1] for p in self._cable_xy]
        cx = (max(xs) + min(xs)) / 2
        cy = (max(ys) + min(ys)) / 2

    
        half_w = max((max(xs) - min(xs)) * self._zoom_margin / 2, 50)
        half_h = max((max(ys) - min(ys)) * self._zoom_margin / 2, 50)

        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def _ll_to_xy(self, lat, lon):
        if HAS_CTX:
            return self._transformer.transform(lon, lat)
        return lon, lat

    # ------------------------------------------------------------------ #

    def _draw(self):
        ax = self._ax
        ax.clear()
        ax.set_facecolor('#161b22')

        xmin, ymin, xmax, ymax = self._bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        # ── satellite image background ── #
        if HAS_CTX:
            try:
                ctx.add_basemap(
                    ax,
                    crs="EPSG:3857",
                    source=ctx.providers.Esri.WorldImagery,
                    zoom="auto",
                    attribution=False,
                )
            except Exception as e:
                print(f"[GeoMapViewer] basemap load failed: {e}")
                ax.set_facecolor('#1a2a3a')

        # ── expected cable path ── #
        if len(self._cable_xy) >= 2:
            xs = [p[0] for p in self._cable_xy]
            ys = [p[1] for p in self._cable_xy]
            ax.plot(xs, ys, color='#ffff00', linewidth=2.5,
                    alpha=0.85, zorder=5, label='Expected Cable')
            # end point marker
            for i, (x, y) in enumerate(self._cable_xy):
                ax.scatter(x, y, c='#ffff00', s=80, zorder=6,
                           edgecolors='white', linewidth=0.8)
                ax.annotate(f' {chr(65+i)}', (x, y), color='#ffff00',
                            fontsize=9, fontweight='bold', zorder=7)

        # ── ROV path ── #
        if len(self._rov_track) >= 2:
            rxs = [p[0] for p in self._rov_track]
            rys = [p[1] for p in self._rov_track]
            ax.plot(rxs, rys, color='#4488ff', linewidth=1.2,
                    alpha=0.5, linestyle='--', zorder=4, label='ROV Track')

        # ── detected points ── #
        if self._detections:
            dxs = [p[0] for p in self._detections]
            dys = [p[1] for p in self._detections]
            # entire path
            if len(self._detections) >= 2:
                ax.plot(dxs, dys, color='#00ff88', linewidth=1.0,
                        alpha=0.6, zorder=7)
            # all points
            ax.scatter(dxs, dys, c='#00ff88', s=60, marker='*',
                       edgecolors='white', linewidth=0.5, zorder=8,
                       label=f'Detected ({len(self._detections)})')
            # latest point
            ax.scatter(dxs[-1], dys[-1], c='#ff4444', s=120, marker='*',
                       edgecolors='white', linewidth=1.0, zorder=9,
                       label='Latest')

        # ── title + legend ── #
        ax.set_title(
            f"{self._title}  |  {len(self._detections)} detections",
            fontsize=10, color='#58a6ff', pad=6
        )
        ax.tick_params(colors='#8b949e', labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor('#30363d')

        handles, labels = ax.get_legend_handles_labels()
        if handles:
            leg = ax.legend(handles, labels, loc='upper right', fontsize=8,
                            framealpha=0.4, facecolor='#0d1117', labelcolor='white')
            leg.get_frame().set_edgecolor('#30363d')

        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

    # ------------------------------------------------------------------ #

    def update_detection(self, lat: float, lon: float):
        """add detected point → update map immediately"""
        x, y = self._ll_to_xy(lat, lon)
        self._detections.append((x, y))
        self._draw()
        plt.pause(0.001)

    def update_rov(self, lat: float, lon: float):
        """add ROV current position (update map every 10 pings)"""
        x, y = self._ll_to_xy(lat, lon)
        self._rov_track.append((x, y))
        if len(self._rov_track) % 10 == 0:
            self._draw()
            plt.pause(0.001)

    def close(self):
        plt.close(self._fig)
        print("[GeoMapViewer] closed")