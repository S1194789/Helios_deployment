# merge_son_files.py
import sys
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CORE_DIR.parent
SDK_DIR = PROJECT_ROOT / 'sdk'

# Ensure SDK path is importable
sys.path.insert(0, str(SDK_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from sdk.blueviewcore import BlueviewCore, BlueviewSonFileReader, BlueviewSonFileWriter

def main():
    lib_path = SDK_DIR / 'libbvtsdk.so.3.5.0'
    if not lib_path.exists():
        print(f"Error: SDK library not found at {lib_path}")
        return

    BlueviewCore.loadBlueviewLibrary(str(lib_path))

    data_dir = CORE_DIR / 'data'
    
    # We will merge Jul_17_2026_153928.son and Jul_17_2026_153928_1.son
    file1 = data_dir / 'Jul_17_2026_153928.son'
    file2 = data_dir / 'Jul_17_2026_153928_1.son'
    outfile = data_dir / 'Jul_17_2026_153928_merged.son'

    if not file1.exists() or not file2.exists():
        print(f"Error: Input files not found. Ensure {file1} and {file2} exist.")
        return

    print(f"Opening first file: {file1.name}")
    reader1 = BlueviewSonFileReader(str(file1), headIndex=0)
    
    print(f"Creating merged file: {outfile.name}")
    writer = BlueviewSonFileWriter(str(outfile), reader1, headIndex=0)

    print(f"Merging pings from {file1.name} (Total: {reader1.pingCount})...")
    count = 0
    for ping in reader1:
        writer.putPing(ping)
        count += 1
        if count % 100 == 0:
            print(f"  Processed {count}/{reader1.pingCount} pings")

    print(f"Opening second file: {file2.name}")
    reader2 = BlueviewSonFileReader(str(file2), headIndex=0)

    print(f"Merging pings from {file2.name} (Total: {reader2.pingCount})...")
    count = 0
    for ping in reader2:
        writer.putPing(ping)
        count += 1
        if count % 100 == 0:
            print(f"  Processed {count}/{reader2.pingCount} pings")

    print(f"Merge complete! Saved to {outfile.name}")

if __name__ == '__main__':
    main()
