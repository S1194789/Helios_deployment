import yaml
import os
from box import ConfigBox
from pathlib import Path
import numpy as np
import scipy.io

CORE_DIR = "/home/s100/Helios_deployment/blueview_ros/blueview_ros/core"

def config_path(p):
    """convert relative path to absolute path based on CORE_DIR"""
    if not p: return p
    path = Path(p)
    return str(CORE_DIR / path) if not path.is_absolute() else str(path)

class ConfigLoader:
    def __init__(self, path = None):
        if path is None : 
             path = CORE_DIR / 'settings.yaml'
        self.path = Path(path)

        if not self.path.exists() : 
            raise FileNotFoundError(f"[cfg] Configuration file not found: {self.path}")
        
        with open(self.path, 'r', encoding='utf-8') as file:
                load_data = yaml.safe_load(file)
        self.cfg = ConfigBox(load_data)
    
try : 
    cfg_data = ConfigLoader().cfg
    print(f"[cfg] Loaded configuration from 'settings.yaml'")
except Exception as e:
    print(f"[cfg] Error loading configuration: {e}")
    cfg_data = None


class TemplateManager:
    """
    MATLAB:
        cable = load([loc_cable, '\', fic_cable]);
        % fic_cable 안의 변수 중 첫 번째 배열을 cable_conv로 사용
    """
    def __init__(self, cfg):
        self._dcfg = cfg.detection
        self._cable_conv: np.ndarray = None
        self._load()

    @property
    def cable_conv(self) -> np.ndarray:
        return self._cable_conv

    def _load(self):
        loc  = config_path(self._dcfg.loc_cable)
        fic  = self._dcfg.fic_cable

        path = Path(loc) / fic
        if not path.suffix:
            path = path.with_suffix('.mat')

        data = scipy.io.loadmat(str(path))

        for key, val in data.items():
            if key.startswith('_'):
                continue
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim >= 2:
                self._cable_conv = arr
                return

        raise ValueError(f"Failed to load [TemplateManager].mat :  {path}")