import sys
import pathlib

# Add the 'core' directory to sys.path so that absolute imports (e.g. from utils, config, processing)
# inside the core directory resolve correctly when run as a ROS 2 node.
core_dir = str(pathlib.Path(__file__).parent.resolve())
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)
