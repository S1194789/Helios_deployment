from pathlib import Path
import numpy as np
import scipy.io

from blueview_ros.core.sources.sonar_frame import FileInfo
from blueview_ros.core.config import config_path

class Normalizer:
    def __init__(self, cfg):
        # Input: cfg (ConfigBox) - settings.yaml root
        self._ncfg = cfg.normalization
        self._img_pournorm: np.ndarray = None
        self._load()

    def _load(self): # File loader 
        if int(self._ncfg.flag_norm_globale) == 0: # No normaliztion 
            self._img_pournorm = None
            return

        loc = config_path(self._ncfg.loc_norm_globale)
        path = Path(loc) / self._ncfg.fic_norm_globale
        data = scipy.io.loadmat(str(path))
        self._img_pournorm = np.asarray(
            data['img_polaire_tout'], dtype=np.float64
        ) # only extract img_polaire_tout from the .mat file and convert to float64 ndarray

    def type_converter(self, img: np.ndarray) -> np.ndarray:
        # Input: img (Raw signal)
        # Output: img (Natural values)
        type_img    = int(self._ncfg.type_img)

        if type_img == 1:
            return np.power(10.0, img / 10.0)
        elif type_img == 2:
            return np.power(10.0, img / 100.0)
        return img.astype(np.float64, copy=True) # when the type img is not 1, 2

    def shape_converter(self, img_pournorm: np.ndarray, img_shape: tuple) -> np.ndarray:
        # Input: img_pournorm (Reference matrix), target_shape (tuple)
        # Output: Reshaped img_pournorm (matching target rows)
        n_target = img_shape[0] # shape of one ping imgae # number of rows
        n_norm   = img_pournorm.shape[0] # number of rows

        if n_norm > n_target: # if the norm is bigger than ping img
            return img_pournorm[:n_target, :]

        if n_norm < n_target: # if the norm is smaller than ping
            extra = np.tile(img_pournorm[-1:, :], (n_target - n_norm, 1))
            return np.vstack([img_pournorm, extra])
        
        return img_pournorm # same shape

    def apply_normalization(self, img: np.ndarray, img_pournorm: np.ndarray) -> np.ndarray:
        # Input: img (Natural), img_pournorm (Fitted ref)
        # Output: Final normalized img
        temp            = np.maximum(1.0, img_pournorm)
        imginv_pournorm = 1.0 / temp

        moy             = float(np.mean(img))
        img_norm        = img * imginv_pournorm # range normalization

        mean_norm = float(np.mean(img_norm))
        if mean_norm != 0.0:
            img = img_norm / mean_norm * moy # restore original mean brightness
        else:
            img = img_norm

        return img