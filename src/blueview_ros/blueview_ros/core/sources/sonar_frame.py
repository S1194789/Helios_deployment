from dataclasses import dataclass, field
import numpy as np

@dataclass
class FileInfo :
    nbPings : int # total ping number
    nbvoies : int # beam number
    nbrange : int # range number
    range_tot : float # max range
    offset : float # start range
    dx : float # range of each pixel
    dy : float
    theta_ouv : float # opening angle
    flag_theta_irregulier : bool
    theta : np.ndarray = field(default = None)
@dataclass
class SonarFrame :
    img : np.ndarray # (nbrange, nbvoies)
     # iping_prov = iping_python
    iping : int
