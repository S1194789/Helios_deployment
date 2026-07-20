# sources/raw_file_source.py
"""
RawFileSource — .son (BlueView) + .bin (SBG) + .txt (timing sync) file read.
provide same interface as BlueViewFile.

timestamp synchronization:
  .txt  col0=PC nanosec / col1=SBG µs  →  Synchroniser (refrence_codes/3sonarSbg2hdf5.py)
  .bin  EKF_NAV(lat/lon/vn/ve/vd) + EKF_EULER(yaw) → ping timestamp with np.interp
"""

import sys
import importlib.util
import types
import io as _io
import struct as _struct
import numpy as np
from pathlib import Path

from sources.sonar_frame import FileInfo, SonarFrame
from config import config_path


# ------------------------------------------------------------------ #
# load module
# ------------------------------------------------------------------ #

def _load_blueviewcore(project_root: Path):
    blw_dir  = project_root / 'sdk'
    lib_path = blw_dir / 'libbvtsdk.so.3.5.0'
    spec = importlib.util.spec_from_file_location('blueviewcore', blw_dir / 'blueviewcore.py')
    blw_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blw_mod)
    blw_mod.BlueviewCore.loadBlueviewLibrary(str(lib_path))
    return blw_mod


def _load_sbg_module(ref_dir: Path):
    spec = importlib.util.spec_from_file_location('sbgprotocol', ref_dir / 'sbgprotocol.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_synchroniser_class(ref_dir: Path, blw_mod, sbg_mod):
    """from refrence_codes/3sonarSbg2hdf5.py get Synchroniser class"""
    sys.modules.setdefault('blueviewcore', blw_mod)
    sys.modules.setdefault('sbgprotocol',  sbg_mod)
    if 'oculus' not in sys.modules:
        stub = types.ModuleType('oculus')
        stub.OculusSonarFileReader = None
        sys.modules['oculus'] = stub
    spec = importlib.util.spec_from_file_location('sonarSbg2hdf5', ref_dir / 'sonarSbg2hdf5.py')
    hdf5_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hdf5_mod)
    return hdf5_mod.Synchroniser


# ------------------------------------------------------------------ #
# SBG .bin parsing
# ------------------------------------------------------------------ #

def _parse_sbg_nav(bin_path: Path, sbg_mod, synchroniser) -> tuple:
    """
    from SBG, get binary EKF_NAV(lat/lon/vn/ve/vd) and EKF_EULER(yaw)
    """
    nav_times_l, lats_l, lons_l = [], [], []
    vn_l, ve_l, vd_l            = [], [], []
    euler_times_l, yaws_l       = [], []

    def _patched_readToStartOfFrame(self):
        synchro0 = self.file.read(1)
        if synchro0 == b'':
            return False
        while True:
            synchro1 = self.file.read(1)
            if synchro1 == b'':
                return False
            if synchro0 == b'\xff' and synchro1 == b'\x5a':
                return True
            synchro0 = synchro1

    sbg_file = sbg_mod.SbgFile(str(bin_path))
    _orig_readFrame = sbg_file.readFrame

    def _quiet_readFrame(_):
        old_out, sys.stdout = sys.stdout, _io.StringIO()
        try:
            return _orig_readFrame()
        except _struct.error:
            return ()
        finally:
            sys.stdout = old_out

    sbg_file.readToStartOfFrame = types.MethodType(_patched_readToStartOfFrame, sbg_file)
    sbg_file.readFrame          = types.MethodType(_quiet_readFrame,            sbg_file)

    for frame in sbg_file:
        ftype = frame.get('type')
        us    = frame.get('timestamp', 0)
        pc_t  = synchroniser.getSbgPcTime(us)

        if ftype == sbg_mod.SBG_ECOM_LOG_EKF_NAV:
            lat = frame.get('latitude')
            lon = frame.get('longitude')
            vn  = frame.get('vn', 0.0)
            ve  = frame.get('ve', 0.0)
            vd  = frame.get('vd', 0.0)
            if lat is not None and lon is not None:
                nav_times_l.append(pc_t)
                lats_l.append(float(lat))
                lons_l.append(float(lon))
                vn_l.append(float(vn) if vn is not None else 0.0)
                ve_l.append(float(ve) if ve is not None else 0.0)
                vd_l.append(float(vd) if vd is not None else 0.0)

        elif ftype == sbg_mod.SBG_ECOM_LOG_EKF_EULER:
            yaw = frame.get('yaw')
            if yaw is not None:
                euler_times_l.append(pc_t)
                yaws_l.append(float(np.degrees(yaw)))

    return (np.array(nav_times_l), np.array(lats_l),    np.array(lons_l),
            np.array(vn_l),        np.array(ve_l),       np.array(vd_l),
            np.array(euler_times_l), np.array(yaws_l))


# ------------------------------------------------------------------ #
# RawFileSource
# ------------------------------------------------------------------ #

class RawFileSource:
    """
    load .son + .bin + .txt raw file
    .
    """

    def __init__(self, cfg):
        self._rcfg = cfg.raw
        self._pcfg = cfg.polar

        loc = config_path(self._rcfg.loc)
        self._son_path = Path(loc) / self._rcfg.son_fic
        self._bin_path = Path(loc) / self._rcfg.bin_fic
        self._txt_path = Path(loc) / self._rcfg.txt_fic

        self._blw_rdr          = None
        self._sync_indices     = []
        self._nav: dict        = {}
        self._timestamps       = []
        self.info: FileInfo    = None
        self._open_ref_count   = 0

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()

    # ---------------------------------------------------------------- #
    # open
    # ---------------------------------------------------------------- #

    def open(self) -> FileInfo:
        if self._open_ref_count > 0:
            self._open_ref_count += 1
            return self.info

        _project_root = Path(__file__).parent.parent.parent
        project_root_str = str(_project_root)
        if 'install/blueview_ros/lib/python3.10/site-packages/blueview_ros' in project_root_str:
            source_root_str = project_root_str.replace(
                'install/blueview_ros/lib/python3.10/site-packages/blueview_ros',
                'src/blueview_ros/blueview_ros'
            )
            if Path(source_root_str).exists():
                _project_root = Path(source_root_str)

        ref_dir       = _project_root / 'reference' / 'hdf5'

        # ── BlueView SDK + .son ──────────────────────────────────── #
        blw = _load_blueviewcore(_project_root)

        head_idx_cfg = getattr(self._rcfg, 'head_index', None)
        head_idx = (int(head_idx_cfg)
                    if head_idx_cfg is not None and str(head_idx_cfg).strip()
                    else None)

        self._blw_rdr = None

        # ──  (Head Selection) ────────────────── #
        potential_heads = [head_idx] if head_idx is not None else range(5)

        for idx in potential_heads:
            try:
                temp_rdr = blw.BlueviewSonFileReader(str(self._son_path), headIndex=idx)
                if temp_rdr.pingCount > 0:
                    self._blw_rdr = temp_rdr
                    print(f"[source] Valid head found at index {idx} (Pings: {temp_rdr.pingCount})")
                    break
            except Exception:
                continue

        if self._blw_rdr is None:
            raise RuntimeError(f"[source] No valid head with pings found in {self._son_path}")

        rdr = self._blw_rdr
        n_pings   = rdr.pingCount
        range_tot = float(rdr.bvt.BVTHead_GetStopRange(rdr.head))
        offset    = float(rdr.bvt.BVTHead_GetStartRange(rdr.head))

        # ── Synchroniser + SBG  ──────────────────────────────── #
        sbg_mod      = _load_sbg_module(ref_dir)
        Synchroniser = _load_synchroniser_class(ref_dir, blw, sbg_mod)
        synchroniser = Synchroniser(str(self._txt_path))

        nav_times, lats, lons, vns, ves, vds, euler_times, yaws = \
            _parse_sbg_nav(self._bin_path, sbg_mod, synchroniser)

        # ── ping timestamp ───────────────────────────────────── #
        ping_timestamps = np.array(
            [rdr.getPing(i).timestamp for i in range(n_pings)],
            dtype=np.float64
        )

        # ── sync ─────────────────────── #
        t_start = max(nav_times[0], euler_times[0], ping_timestamps[0])
        t_end   = min(nav_times[-1], euler_times[-1], ping_timestamps[-1])

        sync_indices  = []
        sync_lats     = []
        sync_lons     = []
        sync_vns      = []
        sync_ves      = []
        sync_vds      = []
        sync_caps     = []
        sync_ts       = []

        for i, ts in enumerate(ping_timestamps):
            if ts < t_start or ts > t_end:
                continue
            sync_indices.append(i)
            sync_lats.append(float(np.interp(ts, nav_times,   lats)))
            sync_lons.append(float(np.interp(ts, nav_times,   lons)))
            sync_vns.append(float(np.interp(ts, nav_times,    vns)))
            sync_ves.append(float(np.interp(ts, nav_times,    ves)))
            sync_vds.append(float(np.interp(ts, nav_times,    vds)))
            sync_caps.append(float(np.interp(ts, euler_times, yaws)))
            sync_ts.append(ts)

        if not sync_indices:
            raise RuntimeError(
                "[source] No overlapping data — "
                "sonar and GNSS files are not same mission."
            )

        self._sync_indices = sync_indices
        self._nav = {
            'lat_ROV': np.array(sync_lats, dtype=np.float64),
            'lon_ROV': np.array(sync_lons, dtype=np.float64),
            'cap_ROV': np.array(sync_caps, dtype=np.float64),
            'vn_ROV':  np.array(sync_vns,  dtype=np.float64),
            've_ROV':  np.array(sync_ves,  dtype=np.float64),
            'vd_ROV':  np.array(sync_vds,  dtype=np.float64),
        }
        self._timestamps = np.array(sync_ts, dtype=np.float64)

        # ── FileInfo ─────────────────────────────────────────────── #
        nbrange, nbvoies = self._get_image_shape()

        dx = (range_tot - offset) / nbrange if nbrange > 0 and (range_tot - offset) > 0 \
             else float(getattr(self._pcfg, 'resol', 0.05))

        theta_ouv = float(self._pcfg.theta_ouv)
        try:
            pass
        except Exception:
            pass

        self.info = FileInfo(
            nbPings               = len(sync_indices),
            nbvoies               = nbvoies,
            nbrange               = nbrange,
            range_tot             = range_tot if range_tot > 0 else float(self._pcfg.range_tot),
            offset                = offset if offset >= 0 else float(self._pcfg.offset),
            dx                    = dx,
            dy                    = dx,
            theta_ouv             = theta_ouv,
            flag_theta_irregulier = False,
            theta                 = None,
        )
        self._open_ref_count = 1
        return self.info

    def _get_image_shape(self) -> tuple:
        ping = self._blw_rdr.getPing(0)
        img  = ping.getMagImage()
        return img.height, img.width

    # ---------------------------------------------------------------- #
    # BlueViewFile interface
    # ---------------------------------------------------------------- #

    def read_navi(self) -> dict:
        self._assert_open()
        return self._nav
    def read_ping(self, iping: int) -> SonarFrame:
        """raw .son ping to SonarFrame img"""
        self._assert_open()
        real_iping = self._sync_indices[iping]
        ping = self._blw_rdr.getPing(real_iping)
        arr  = ping.getMagImage().getRangeImage().copy()
        return SonarFrame(img=arr, iping=iping)

    def get_synced_packet(self, idx: int):
        """get (SonarFrame, nav_dict) """
        self._assert_open()
        if idx < 0 or idx >= len(self._sync_indices):
            return None, None
        frame = self.read_ping(idx)
        nav = {
            'lat_ROV':   self._nav['lat_ROV'][idx],
            'lon_ROV':   self._nav['lon_ROV'][idx],
            'cap_ROV':   self._nav['cap_ROV'][idx],
            'vn_ROV':    self._nav['vn_ROV'][idx],
            've_ROV':    self._nav['ve_ROV'][idx],
            'vd_ROV':    self._nav['vd_ROV'][idx],
            'timestamp': self._timestamps[idx],
        }
        return frame, nav

    def ping_range(self) -> range:
        """get iping_deb/fin/pas range"""
        self._assert_open()
        nb            = self.info.nbPings
        iping_deb     = min(int(self._rcfg.iping_deb_ProV), nb - 1)
        iping_fin_raw = self._rcfg.iping_fin_ProV
        pas           = int(self._rcfg.pas)

        if str(iping_fin_raw).lower() == 'end' or int(iping_fin_raw) == -1:
            iping_fin = nb - 1
        else:
            iping_fin = min(int(iping_fin_raw), nb - 1)

        return range(iping_deb, iping_fin + 1, pas)

    def close(self):
        if self._open_ref_count > 1:
            self._open_ref_count -= 1
            return
        self._open_ref_count = 0
        self._blw_rdr = None
        self.info     = None

    def _assert_open(self):
        if self.info is None:
            raise RuntimeError("File not opened. Call open() first.")