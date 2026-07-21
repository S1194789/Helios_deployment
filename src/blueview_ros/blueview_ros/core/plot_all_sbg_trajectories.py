# plot_all_sbg_trajectories.py
import sys
import struct
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CORE_DIR = Path(__file__).resolve().parent

def fast_parse_sbg(bin_path):
    with open(bin_path, 'rb') as f:
        data = f.read()
    
    lats, lons = [], []
    idx = 0
    length = len(data)
    
    while idx < length - 6:
        sync = data.find(b'\xff\x5a', idx)
        if sync == -1:
            break
        idx = sync + 2
        if idx + 4 > length:
            break
        msg_id, msg_cls, msg_len = struct.unpack('<BBH', data[idx:idx+4])
        idx += 4
        if idx + msg_len + 3 > length:
            break
        
        if msg_cls == 0 and msg_id == 8: # EKF_NAV
            payload = data[idx:idx+msg_len]
            if len(payload) >= 44:
                lat, lon = struct.unpack('<dd', payload[28:44])
                if lat != 0 and lon != 0 and np.isfinite(lat) and np.isfinite(lon):
                    lats.append(lat)
                    lons.append(lon)
        idx += msg_len + 3

    return np.array(lats), np.array(lons)

def main():
    target_dir = CORE_DIR / 'data' / 'data_mag_bourgblanc_jullet'
    png_dir = target_dir / 'png'
    png_dir.mkdir(parents=True, exist_ok=True)

    # Clean existing PNG files
    for old_png in png_dir.glob('*.png'):
        try:
            old_png.unlink()
        except Exception as e:
            print(f"Error removing {old_png.name}: {e}")

    # Cable buoy priors from settings.yaml (No GT Cable)
    yellow_cable = [
        [48.492153257281196, -4.50372492476573],
        [48.492119275973415, -4.504077939451238]
    ]
    orange_cable = [
        [48.491985261640174, -4.503988606163153],
        [48.4920577872879, -4.5038609478917255]
    ]

    # Collect all ellipse_A_*.bin files
    bin_files = sorted(list(target_dir.glob('ellipse_A_*.bin')))
    top_bins = sorted(list((CORE_DIR / 'data').glob('ellipse_A_*.bin')))
    for b in top_bins:
        if b not in bin_files:
            bin_files.append(b)

    print(f"Found {len(bin_files)} SBG Ellipse A binary files.")

    all_trajectories = {}

    for bin_path in bin_files:
        name = bin_path.stem
        try:
            lats, lons = fast_parse_sbg(bin_path)

            if len(lats) == 0:
                print(f"Skipping {name}: No valid EKF_NAV frames found.")
                continue

            # Bounding box filter for outliers
            valid_mask = (lats > 48.0) & (lats < 49.0) & (lons > -5.0) & (lons < -4.0)
            lats = lats[valid_mask]
            lons = lons[valid_mask]

            if len(lats) == 0:
                print(f"Skipping {name}: All points filtered out.")
                continue

            all_trajectories[name] = (lats, lons)

            # Individual Plot
            fig, ax = plt.subplots(figsize=(10, 8))

            # Cable buoy priors only (GT Cable removed)
            y_lats = [pt[0] for pt in yellow_cable]
            y_lons = [pt[1] for pt in yellow_cable]
            ax.plot(y_lons, y_lats, color='gold', marker='o', linestyle='-', linewidth=2.2,
                    label='Yellow Buoy Cable Prior', alpha=0.95)

            o_lats = [pt[0] for pt in orange_cable]
            o_lons = [pt[1] for pt in orange_cable]
            ax.plot(o_lons, o_lats, color='darkorange', marker='s', linestyle='-', linewidth=2.2,
                    label='Orange Buoy Cable Prior', alpha=0.95)

            # USV Trajectory
            ax.plot(lons, lats, color='teal', linestyle='-', linewidth=1.8, label=f'Trajectory ({len(lats)} pts)', alpha=0.85)
            ax.scatter(lons[0], lats[0], color='green', marker='^', s=70, zorder=5, label='Start Point')
            ax.scatter(lons[-1], lats[-1], color='red', marker='v', s=70, zorder=5, label='End Point')

            ax.set_xlabel('Longitude (deg)', fontsize=11)
            ax.set_ylabel('Latitude (deg)', fontsize=11)
            ax.set_title(f'GNSS Trajectory & Cable Map\n[{name}]', fontsize=13, weight='bold')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.legend(loc='upper right', fontsize=9)
            ax.ticklabel_format(useOffset=False, style='plain')

            out_png = png_dir / f"{name}_map.png"
            plt.savefig(out_png, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"[Saved] {out_png.name} ({len(lats)} points)")

        except Exception as e:
            print(f"Error processing {name}: {e}")

    # Overview Combined Plot
    if len(all_trajectories) > 0:
        fig_all, ax_all = plt.subplots(figsize=(14, 11))

        y_lats = [pt[0] for pt in yellow_cable]
        y_lons = [pt[1] for pt in yellow_cable]
        ax_all.plot(y_lons, y_lats, color='gold', marker='o', linestyle='-', linewidth=2.5,
                label='Yellow Buoy Cable Prior', alpha=0.95, zorder=10)

        o_lats = [pt[0] for pt in orange_cable]
        o_lons = [pt[1] for pt in orange_cable]
        ax_all.plot(o_lons, o_lats, color='darkorange', marker='s', linestyle='-', linewidth=2.5,
                label='Orange Buoy Cable Prior', alpha=0.95, zorder=10)

        colors = plt.cm.tab20(np.linspace(0, 1, len(all_trajectories)))
        for idx, (tname, (lats, lons)) in enumerate(all_trajectories.items()):
            ax_all.plot(lons, lats, color=colors[idx], linestyle='-', linewidth=1.2, alpha=0.7, label=tname[:28])

        ax_all.set_xlabel('Longitude (deg)', fontsize=12)
        ax_all.set_ylabel('Latitude (deg)', fontsize=12)
        ax_all.set_title(f'All SBG Ellipse A Trajectories Overview ({len(all_trajectories)} datasets)', fontsize=14, weight='bold')
        ax_all.grid(True, linestyle=':', alpha=0.6)
        ax_all.legend(loc='upper right', bbox_to_anchor=(1.35, 1.0), fontsize=8)
        ax_all.ticklabel_format(useOffset=False, style='plain')

        overview_png = png_dir / "00_ALL_trajectories_overview.png"
        plt.savefig(overview_png, dpi=200, bbox_inches='tight')
        plt.close(fig_all)
        print(f"[Saved Overview] {overview_png.name}")

if __name__ == '__main__':
    main()
