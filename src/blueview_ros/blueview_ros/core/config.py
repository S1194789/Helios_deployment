import yaml
import os
from box import ConfigBox
from pathlib import Path


class ConfigLoader:
    def __init__(self, path = None):
        if path is None : 
             path = Path(__file__).parent / 'settings.yaml'
        self.path = Path(path)

        if not self.path.exists() : 
            raise FileNotFoundError(f"[cfg] Configuration file not found: {self.path}")
        
        with open(self.path, 'r', encoding='utf-8') as file:
                load_data = yaml.safe_load(file)
        
        base_dir = self.path.parent
        self.cfg = ConfigBox(self._resolve_paths(load_data, base_dir))

    def _resolve_paths(self, data, base_dir):
        if isinstance(data, dict):
            return {k: self._resolve_paths(v, base_dir) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._resolve_paths(i, base_dir) for i in data]
        elif isinstance(data, str) and (data.startswith('./') or data.startswith('../')):
            return str((base_dir / data).resolve())
        return data
    
try : 
    cfg_data = ConfigLoader().cfg
    print(f"[cfg] Loaded configuration from 'settings.yaml'")
except Exception as e:
    print(f"[cfg] Error loading configuration: {e}")
    cfg_data = None


import numpy as np
import scipy.io

class TemplateManager:
    def __init__(self, cfg):
        self._dcfg = cfg.detection
        self._cable_conv: np.ndarray = None
        self._load()

    @property
    def cable_conv(self) -> np.ndarray:
        return self._cable_conv

    def _load(self):
        loc  = self._dcfg.loc_cable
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