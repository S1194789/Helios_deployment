import sys
import pathlib


core_dir = str(pathlib.Path(__file__).parent.resolve())
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)
