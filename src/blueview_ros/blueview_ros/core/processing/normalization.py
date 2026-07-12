from pathlib import Path
import numpy as np
import scipy.io

from blueview_ros.core.sources.sonar_frame import FileInfo
from blueview_ros.core.config import config_path

class Normalizer:
    def __init__(self, cfg):
        # Load config
        self._ncfg = cfg.normalization
        self._img_pournorm: np.ndarray = None
        self._load()

    def _load(self):  
        if int(self._ncfg.flag_norm_globale) == 0: # No normalization 
            self._img_pournorm = None
            return

        loc = config_path(self._ncfg.loc_norm_globale)
        path = Path(loc) / self._ncfg.fic_norm_globale
        data = scipy.io.loadmat(str(path))
        self._img_pournorm = np.asarray(
            data['img_polaire_tout'], dtype=np.float32
        ) # Extract reference matrix

    def type_converter(self, img: np.ndarray) -> np.ndarray:
        # Convert raw signal to natural values
        type_img    = int(self._ncfg.type_img)

        if type_img == 1:
            return np.power(10.0, img / 10.0)
        elif type_img == 2:
            return np.power(10.0, img / 100.0)
        return img.astype(np.float32, copy=True) 

    def shape_converter(self, img_pournorm: np.ndarray, img_shape: tuple) -> np.ndarray:
        # Match reference matrix shape
        n_target = img_shape[0] 
        n_norm   = img_pournorm.shape[0] 

        if n_norm > n_target: 
            return img_pournorm[:n_target, :]

        if n_norm < n_target: 
            extra = np.tile(img_pournorm[-1:, :], (n_target - n_norm, 1))
            return np.vstack([img_pournorm, extra])
        
        return img_pournorm 

    def apply_normalization(self, img: np.ndarray, img_pournorm: np.ndarray) -> np.ndarray:
        # Normalize image
        temp            = np.maximum(1.0, img_pournorm)
        imginv_pournorm = 1.0 / temp

        moy             = float(np.mean(img))
        img_norm        = img * imginv_pournorm 

        mean_norm = float(np.mean(img_norm))
        if mean_norm != 0.0:
            img = img_norm / mean_norm * moy 
        else:
            img = img_norm

        return img