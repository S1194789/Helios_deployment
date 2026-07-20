import sys
import argparse
from pathlib import Path
import importlib.util
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Setup paths for standalone execution and config imports
utils_dir = Path(__file__).resolve().parent
core_dir = utils_dir.parent
pkg_dir = core_dir.parent

sys.path.insert(0, str(core_dir))
sys.path.insert(0, str(pkg_dir))

from config import cfg_data, config_path

def load_blueviewcore(project_root: Path):
    blw_dir  = project_root / 'sdk'
    lib_path = blw_dir / 'libbvtsdk.so.3.5.0'
    spec = importlib.util.spec_from_file_location('blueviewcore', blw_dir / 'blueviewcore.py')
    blw_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blw_mod)
    blw_mod.BlueviewCore.loadBlueviewLibrary(str(lib_path))
    return blw_mod

def main():
    parser = argparse.ArgumentParser(description="Generate BlueView FLS Polar Normalization from a raw .son file")
    parser.add_argument("son_path", type=str, nargs="?", default=None,
                        help="Path to the .son file. If not provided, will read from settings.yaml")
    parser.add_argument("--start", type=str, default="0", help="Start ping index (0-based, default: 0)")
    parser.add_argument("--end", type=str, default="end", help="End ping index (0-based, default: 'end')")
    parser.add_argument("--head", type=int, default=None, help="Head index to read (default: auto detect)")
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting and saving PNG figures")
    args = parser.parse_args()

    # Determine .son file path
    if args.son_path:
        son_path = Path(args.son_path).resolve()
    else:
        # Load from settings.yaml
        if cfg_data is None:
            print("Error: Could not load configuration from settings.yaml, and no .son path was provided.")
            sys.exit(1)
        loc = config_path(cfg_data.raw.loc)
        son_path = Path(loc) / cfg_data.raw.son_fic

    if not son_path.exists():
        print(f"Error: .son file not found at: {son_path}")
        sys.exit(1)

    print(f"Reading FLS data from: {son_path}")

    # Load SDK
    blw = load_blueviewcore(pkg_dir)

    # Find valid head index
    rdr = None
    potential_heads = [args.head] if args.head is not None else range(5)
    for idx in potential_heads:
        try:
            temp_rdr = blw.BlueviewSonFileReader(str(son_path), headIndex=idx)
            if temp_rdr.pingCount > 0:
                rdr = temp_rdr
                print(f"Valid head found at index {idx} (Total Pings: {temp_rdr.pingCount})")
                break
        except Exception:
            continue

    if rdr is None:
        print(f"Error: No valid head with pings found in {son_path}")
        sys.exit(1)

    total_pings = rdr.pingCount

    # Determine start and end ping indices
    try:
        ping_deb = int(args.start)
    except ValueError:
        ping_deb = 0

    if args.end.lower() == 'end':
        ping_fin = total_pings - 1
    else:
        try:
            ping_fin = min(int(args.end), total_pings - 1)
        except ValueError:
            ping_fin = total_pings - 1

    ping_deb = max(0, min(ping_deb, total_pings - 1))
    ping_fin = max(ping_deb, min(ping_fin, total_pings - 1))
    ping_indices = list(range(ping_deb, ping_fin + 1))
    nb_img = len(ping_indices)

    print(f"Averaging pings from {ping_deb} to {ping_fin} (total pings: {nb_img})")

    # Initialize polar image summation
    img_polaire_tout = None

    # Loop through pings and accumulate polar images
    for i, iping in enumerate(ping_indices):
        ping = rdr.getPing(iping)
        # getRangeImage() returns a 2D numpy array of shape (nbrange, nbvoies)
        arr = ping.getMagImage().getRangeImage().astype(np.float64)

        if img_polaire_tout is None:
            img_polaire_tout = np.zeros_like(arr)
        
        img_polaire_tout += arr

        if (i + 1) % 100 == 0 or i + 1 == nb_img:
            print(f"Processed {i + 1}/{nb_img} pings...")

    # Normalize by the number of pings
    img_polaire_tout /= nb_img

    # Save to .mat files
    stem = son_path.stem
    # Save the averaged polar matrix
    out_name = f"{stem}_polaire_ping{ping_deb}a{ping_fin}.mat"
    out_path = son_path.parent / out_name
    scipy.io.savemat(str(out_path), {'img_polaire_tout': img_polaire_tout})
    print(f"Saved average polar image matrix to: {out_path}")

    # Calculate average by channel (voie) for Blazed array filtering
    # In MATLAB, fact_norm = mean(img_polaire_tout) computes the mean of each column.
    # For a (nbrange, nbvoies) matrix, we take the mean along axis 0 (range dimension)
    # resulting in a shape of (1, nbvoies)
    fact_norm = np.mean(img_polaire_tout, axis=0).reshape(1, -1)
    
    out_norm_name = f"moy_par_voie_FLS_{stem}_polaire_ping{ping_deb}a{ping_fin}.mat"
    out_norm_path = son_path.parent / out_norm_name
    scipy.io.savemat(str(out_norm_path), {'fact_norm': fact_norm})
    print(f"Saved channel normalization factors to: {out_norm_path}")

    # Plot and save figures if not disabled
    if not args.no_plot:
        # Load colormap if present
        sand_cmap = 'viridis'
        sand_mat_path = core_dir / 'data' / 'sand3.mat'
        if sand_mat_path.exists():
            try:
                col_data = scipy.io.loadmat(str(sand_mat_path))
                if 'sand3' in col_data:
                    sand_cmap = ListedColormap(col_data['sand3'])
                    print("Loaded custom 'sand3' colormap.")
            except Exception as e:
                print(f"Warning: Failed to load custom colormap from {sand_mat_path}: {e}")

        # Plot averaged polar image
        plt.figure(figsize=(10, 5))
        # origin='lower' is equivalent to axis xy in MATLAB
        plt.imshow(img_polaire_tout, cmap=sand_cmap, aspect='auto', origin='lower')
        plt.colorbar(label='Intensity')
        plt.title(f"Superposition des pings {ping_deb} a {ping_fin}")
        plt.xlabel('Channels (Beams)')
        plt.ylabel('Range Bins')
        
        png_path = son_path.parent / f"{stem}_polaire_ping{ping_deb}a{ping_fin}.png"
        plt.savefig(str(png_path), bbox_inches='tight', dpi=150)
        print(f"Saved superposition plot to: {png_path}")

        # Plot final single ping for comparison
        plt.figure(figsize=(10, 5))
        last_ping_arr = rdr.getPing(ping_indices[-1]).getMagImage().getRangeImage()
        plt.imshow(last_ping_arr, cmap=sand_cmap, aspect='auto', origin='lower')
        plt.colorbar(label='Intensity')
        plt.title(f"Ping {ping_indices[-1]}")
        plt.xlabel('Channels (Beams)')
        plt.ylabel('Range Bins')

        png_last_path = son_path.parent / f"{stem}_polaire_ping{ping_indices[-1]}.png"
        plt.savefig(str(png_last_path), bbox_inches='tight', dpi=150)
        print(f"Saved single ping plot to: {png_last_path}")
        
        plt.close('all')

if __name__ == '__main__':
    main()
