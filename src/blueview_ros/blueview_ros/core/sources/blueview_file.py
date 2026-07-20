from pathlib import Path
import numpy as np
import h5py
from sources.sonar_frame import FileInfo, SonarFrame

from config import config_path

class BlueViewFile :
    def __init__(self, cfg) :
        self._scfg = cfg.source # import source configuration in yaml file
        self._pcfg = cfg.polar # import polar configuration in yaml
        self._ds = cfg.source.datasets # dataset name defined in yaml file

        loc = config_path(self._scfg.loc_HDF5)
        self.file_path = Path(loc) / self._scfg.fic_HDF5
        self._h5 : h5py.File = None # file is not opened yet
        self.info : FileInfo = None # file info is not filled yet. it will be loaded when the file is opened

    def __enter__(self): # to open the file continuously until the last ping
        self.open()
        return self
    def __exit__(self, *args):
        #print(args)
        self.close()

    def open(self)  -> FileInfo : # return fileinfo
        self._h5 = h5py.File(self.file_path, 'r') # self._h5 is not None but h5py.File(), it is the opened file
        wf_shape = self._h5['waterfall'].shape
        nbrange = int(wf_shape[0]) # front range
        nbvoies = int(wf_shape[1]) # side range beam number
        nbPings = int(wf_shape[2]) # ping 소냐갸 몇개의핑을 쐇는지

        range_tot = float(self._pcfg.range_tot) # default number
        offset = float(self._pcfg.offset)

        if 'config' in self._h5 :  # self._ds.config is "config" in yaml -> source -> datasets -> config
            try :
                cfg_data = self._h5['config'] # self._h5['config']
                cfg_dim = cfg_data[0] if cfg_data.ndim > 0 else cfg_data[()] #cfg record
                range_tot = float(cfg_dim['range'])
                offset = float(cfg_dim['min_range'])
            except(KeyError, IndexError, ValueError) as e:
                print(f"use default range parameters due to error: {e}")
                pass
        dx = (range_tot-offset)/nbrange
        dy = dx
        theta_ouv = float(self._pcfg.theta_ouv) # default number
        flag_theta_irregulier = bool(self._pcfg.flag_theta_irregulier)
        theta = None
        #print(list(self._h5.keys()))

        if 'beams' in self._h5 :  # if there is 'beams' in h5
            theta_raw = np.asarray(self._h5['beams'], dtype = np.float64)
            theta_ouv = float(abs(theta_raw[-1]-theta_raw[0]))
            diffbeam = np.diff(theta_raw)

            if np.isclose(np.min(diffbeam), np.max(diffbeam)):
                flag_theta_irregulier = False
                theta = None
            else :
                flag_theta_irregulier = True
                theta = theta_raw
        self.info = FileInfo(
            nbPings               = nbPings,
            nbvoies               = nbvoies,
            nbrange               = nbrange,
            range_tot             = range_tot,
            offset                = offset,
            dx                    = dx,
            dy                    = dy,
            theta_ouv             = theta_ouv,
            flag_theta_irregulier = flag_theta_irregulier,
            theta                 = theta,
        )
        return self.info

    def read_navi(self) -> dict :
        self._assert_open()
        data_nav = self._h5['motion'][:]
        return{
            'lat_ROV' : np.asarray(data_nav['latitude'],dtype=np.float64),
            'lon_ROV' : np.asarray(data_nav['longitude'],dtype=np.float64),
            'cap_ROV' : np.asarray(data_nav['heading'],dtype=np.float64),
        }
    def read_ping(self, iping : int) -> SonarFrame :
        self._assert_open()
        raw = self._h5[self._ds.waterfall][:,:,iping] # 601*768
        img = np.asarray(raw, dtype = np.float64)

        if img.shape[0] == self.info.nbvoies :
            img = img.T
        return SonarFrame(
            img = img,
            iping = iping
        )
    def ping_range(self) -> range :  # like (1085, 1121, 1) start finish and step
        self._assert_open()
        iping_deb = int(self._scfg.iping_deb_ProV)
        iping_fin_raw = self._scfg.iping_fin_ProV
        pas = int(self._scfg.pas)

        if str(iping_fin_raw).lower() == 'end' or int(iping_fin_raw) == -1 : # if the user wants to read until the last ping, they can write "end" or -1 in yaml file
            iping_fin = self.info.nbPings -1 # because it starts from 0
        else :
            iping_fin = int(iping_fin_raw)
        return range(iping_deb, iping_fin+1, pas)

    def close(self) :
        if self._h5 is not None : # if the file is open, close it
            self._h5.close()
            self._h5 = None

    def _assert_open(self):
        if self._h5 is None:
            raise RuntimeError("File is not open. Please call open() method before reading data."   )


