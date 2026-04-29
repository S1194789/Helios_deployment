
from dataclasses import dataclass
import numpy as np
from blueview_ros.core.utils.geo_converter import GeoConverter
from blueview_ros.core.sources.sonar_frame import FileInfo

@dataclass
class NavResult :
    x_FLS : np.ndarray
    y_FLS : np.ndarray
    depx_cum : np.ndarray
    depy_cum : np.ndarray
    cap_cable : float
    ddmin_cableFLS : np.ndarray # min distance bw cable and sonar
    diff_ddmin_cableFLS : np.ndarray
    iddmin_cableFLS : np.ndarray
    dep_th_mod : np.ndarray
    x_utm_cable : np.ndarray
    y_utm_cable : np.ndarray
    x_ROV : np.ndarray
    y_ROV : np.ndarray

class NavigationProcessor :

    def __init__(self, cfg):
        self._ncfg = cfg.navigation
        self._mcfg = cfg.mosaic
        self._tcfg = cfg.tracking
        self._geo = GeoConverter(cfg)


    def process(self, nav : dict, info : FileInfo) -> NavResult :
        lat_ROV = np.asarray(nav['lat_ROV'], dtype=np.float64)
        lon_ROV = np.asarray(nav['lon_ROV'], dtype=np.float64)
        cap_ROV = np.asarray(nav['cap_ROV'], dtype=np.float64)

        latlonCable = np.array(self._ncfg.latlonCable, dtype = np.float64)
        x_ROV, y_ROV = self._to_utm(lat_ROV, lon_ROV)
        x_FLS, y_FLS = self._lever_arm(x_ROV, y_ROV, cap_ROV)
        depx_cum, depy_cum = self._dep_cum(x_FLS, y_FLS, info.dx, info.dy)
        p = self._cable_polyfit(latlonCable)
        cap_cable = self._cap_cable(latlonCable)
        x_utm_cable, y_utm_cable = self._cable_utm(x_FLS, y_FLS, p, info.dx)
        ddmin, diff_ddmin, iddmin, delta_y_cable = self._cable_sonar_distance(x_FLS, y_FLS, x_utm_cable, y_utm_cable)
        dep_th_mod = self._dep_th_mod(iddmin, delta_y_cable, len(x_FLS))
        return NavResult(
            x_FLS=x_FLS,
            y_FLS=y_FLS,
            depx_cum=depx_cum,
            depy_cum=depy_cum,
            cap_cable=cap_cable,
            ddmin_cableFLS=ddmin,
            diff_ddmin_cableFLS=diff_ddmin,
            iddmin_cableFLS=iddmin,
            dep_th_mod=dep_th_mod,
            x_utm_cable=x_utm_cable,
            y_utm_cable=y_utm_cable,
            x_ROV=x_ROV,
            y_ROV=y_ROV,
        )


    def _to_utm(self, lat_ROV : np.ndarray, lon_ROV : np.ndarray):
       x_ROV,y_ROV = self._geo.ll2utm(lat_ROV, lon_ROV)
       return (np.asarray(x_ROV, dtype=np.float64), np.asarray(y_ROV, dtype=np.float64))


    def _lever_arm(self, x_ROV : np.ndarray, y_ROV : np.ndarray, cap_ROV : np.ndarray):
        bras_levier = float(self._ncfg.bras_levier)
        iflag_levier=int(self._ncfg.iflag_levier)
        biais_cap = float(self._ncfg.biais_cap)

        if iflag_levier :
            ang = -cap_ROV + 90.0 + biais_cap
            x_FLS = x_ROV + bras_levier * np.cos(np.deg2rad(ang))
            y_FLS = y_ROV + bras_levier * np.sin(np.deg2rad(ang))
        else :
            x_FLS = x_ROV.copy()
            y_FLS = y_ROV.copy()
        return x_FLS, y_FLS


    def _dep_cum(self, x_FLS : np.ndarray, y_FLS : np.ndarray, dx : float, dy : float):
        ddx = np.concatenate([[0.0],np.diff(x_FLS)])
        depx_cum = np.cumsum(ddx)/dx # meter to pixel (Float로 정밀도 유지)
        ddy = np.concatenate([[0.0],np.diff(y_FLS)])
        depy_cum = np.cumsum(ddy)/dy
        return depx_cum, depy_cum


    def _cable_polyfit(self,latlonCable : np.ndarray)->np.ndarray:
        p = np.polyfit(latlonCable[:,1], latlonCable[:,0],1) # MATLAB: p=polyfit(lon,lat,1)
        return p


    def _cap_cable(self, latlonCable : np.ndarray) -> float :
        cap_cable_cfg = self._mcfg.cap_cable
        if str(cap_cable_cfg).lower() == 'auto':
            x_c , y_c = self._geo.ll2utm(
                latlonCable[:,0], latlonCable[:,1]
            )
            ang_rot_cable = np.arctan2(
                y_c[0]-y_c[1],
                x_c[0]-x_c[1]
            )
            return float(-90.0 + np.degrees(ang_rot_cable))
        return float(cap_cable_cfg)


    def _cable_utm(self,x_FLS : np.ndarray, y_FLS : np.ndarray, p : np.ndarray, dx : float):
        lat_sonar, lon_sonar = self._geo.utm2ll(x_FLS, y_FLS)
        n_pts = max(2, int(round(float(np.max(x_FLS)-float(np.min(x_FLS)))/dx))+1)
        # 2보다 작으면 2를 써라 최소값은 2다 최대값ㅇ르 그냥 1개 찾는것 픽셀이동값
        # x 방향 전체 거리 max-min 그리고 그걸 dx로 나눠서 총 몇픽셀이동햇는지 해서 총픽샐개수 정수로 개수니까 그리고 시작점포함해야하니까 +1 아웃풋은 한갠데 값이 2보다 큰걸 선택
        lon_test = np.linspace(float(np.min(lon_sonar)), float(np.max(lon_sonar)), n_pts)
        if len(p) == 2: # 그러면 이건 1차식이야 직선이야 케이블을 점들의 집합으로
            lat_test = p[0]*lon_test + p[1]
        else : # 이건 2차식이야 곡선이야
            lat_test = p[0]*lon_test**2 + p[1]*lon_test + p[2]
        x_utm_cable, y_utm_cable = self._geo.ll2utm(lat_test, lon_test)
        return(np.asarray(x_utm_cable, dtype = np.float64),
        np.asarray(y_utm_cable, dtype = np.float64))

    # 케이블과 소냐의 최소거리계산
    def _cable_sonar_distance(self, x_FLS: np.ndarray, y_FLS: np.ndarray,
        x_utm_cable: np.ndarray, y_utm_cable: np.ndarray) :
        X_FLS , X_cable= np.meshgrid(x_FLS, x_utm_cable)
        Y_FLS, Y_cable = np.meshgrid(y_FLS, y_utm_cable)
        # dd_cableFLS.shape = (len(x_utm_cable), len(x_FLS))
        dd_cableFLS = np.sqrt((X_FLS - X_cable)**2 + (Y_FLS - Y_cable)**2)
        iddmin = np.argmin(dd_cableFLS, axis=0) # axis=0 = 각 열(=각 ping)에서 최소값 찾기
        ddmin = dd_cableFLS[iddmin, np.arange(len(x_FLS))]
        diff_ddmin = np.diff(ddmin) # 거리변화량
        delta_y_cable = Y_cable - Y_FLS # 케이블과 소냐의 y좌표 차이 (케이블이 소냐보다 위에 있는지 아래에 있는지)
        return ddmin, diff_ddmin, iddmin, delta_y_cable

    # 케이블과 소냐의 깊이차로 + - 정한후 임계값 부호 보정
    def _dep_th_mod(self, iddmin: np.ndarray, delta_y_cable: np.ndarray,n_pings: int) -> np.ndarray:
        dep_th = float(self._tcfg.dep_th) # threshold for depth difference
        delta_y_min = delta_y_cable[iddmin, np.arange(n_pings)] #
        dep_th_mod = dep_th * np.sign(delta_y_min) # 사인은 +1 -1만 내놓음
        dep_th_mod[dep_th_mod == 0.0] = dep_th # 부호 안붙은 threshold
        return dep_th_mod

