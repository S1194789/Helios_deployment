import ctypes
from ctypes import c_float, c_uint16, c_char_p, POINTER, cast
from blueview_ros.sdk.blueviewcore import BlueviewCore, BlueviewSonar, BlueviewDummySonar, BlueviewPing, BlueviewMagImage
from dataclasses import dataclass
import numpy as np
import time


@dataclass
class FileInfo:
    nbPings: int
    nbvoies: int
    nbrange: int
    range_tot: float
    offset: float
    dx: float
    dy: float
    theta_ouv: float
    flag_theta_irregulier: bool = False
    theta: np.ndarray = None

@dataclass 
class SonarFrame : 
    img_polar : np.ndarray
    img_fan : np.ndarray
    iping : int

class LiveSonarSource : 
    def __init__(self, ip, lib_path,cfg=None):
        # --- 1. initialize variables ---
        self.ip = ip
        self.lib_path = lib_path
        self.cfg = cfg
        BlueviewCore.loadBlueviewLibrary(self.lib_path)
        self.sonar = BlueviewDummySonar()
        self.sonar.rhoThetaImage = True  # Default to R-Theta for visualization
        self.heads = []
        self.head_dic = {}
        self.head = None
        self.connected = False

    def connect(self) -> bool :
        try :
            # --- 1. connect to blueview ---
            print(f'[blueview] connecting to blueview{self.ip}..')
            self.sonar.open(c_char_p(b"NET"), c_char_p(self.ip.encode()))

            # --- 2. get head count ---
            head_count = self.sonar.getHeadCount()
            print(f'[blueview] sonar connected. detected : {head_count} heads')

            # --- 3. get head info ---
            for i in range(head_count):
                h = self.sonar.getHead(i)
                freq_hz = h.bvt.BVTHead_GetCenterFreq(h.head)
                freq_khz = freq_hz // 1000
                self.heads.append(h)
                self.head_dic[freq_khz] = h
                print(f'[blueview] Head [{i}] : {freq_khz} kHz')
            # --- 4. set default head ---
            if self.heads:
                self.head = self.heads[0]
                self.sonar.head = self.head.head # Update SDK's current head
                self.sonar.setImageType(BlueviewCore.BVTHEAD_IMAGE_RTHETA)
                current_freq = h.bvt.BVTHead_GetCenterFreq(self.head.head) // 1000
                print(f'[blueview] default head : {current_freq} kHz')
            
            # checking Serial number 
            #sn = ctypes.create_string_buffer(32)
            #self.sonar.bvt.BVTSonar_GetSerialNumber(self.sonar.sonar, sn, 32)
            #print(f"[SonarSource] Finalizing Connection... Serial: {sn.value.decode()}")
            self.connected = True
            return True
        except Exception as e:
            print(f'[blueview] failed to connect to blueview {self.ip}.. Error: {e}')
            return False
    
    def select_head(self, freq_khz: int) -> bool:
        # --- 1. check connected ---
        if not self.connected:
            return False
        # --- 2. check frequency ---
        if freq_khz in self.head_dic:
            self.head = self.head_dic[freq_khz]
            # --- 3. update SDK current head ---
            self.sonar.head = self.head.head 
            # --- 4. set image type ---
            self.sonar.setImageType(BlueviewCore.BVTHEAD_IMAGE_RTHETA)
            print(f"[blueview] switched to {freq_khz} kHz.")
            return True
        else:
            print(f"[blueview] Invalid Frequency: {freq_khz} kHz. Available: {list(self.head_dic.keys())}")
            return False

    def set_range(self, start: float, stop: float) -> bool:
        # --- 1. check connected ---
        if not self.connected or self.head is None:
            return False   
        try:
            # --- 2. set range ---
            range_set = self.head.bvt.BVTHead_SetRange(self.head.head, c_float(start), c_float(stop))
            if range_set == 0:
                print(f"[blueview] Range updated: {start:.1f}m ~ {stop:.1f}m")
                return True
            else:
                print(f"[blueview] Failed to set range (Error code: {range_set})")
                return False
        except Exception as e:
            print(f"[blueview] set_range failed: {e}")
            return False
    
    def get_ping(self, ping_idx: int):
        """
        Returns: (SonarFrame, FileInfo, timestamp)
        """
        if not self.connected or self.head is None:
            return None, None, None
        try:
            # --- 1. get_ping_count ---
            ping_count = self.head.getPingCount()
            if ping_count <= 0: return None, None, None
            
            # --- 2. get_ping ---
            ping_obj = self.head.getPing(ping_count - 1)
            ts = ping_obj.getTimestamp()
            
            # --- 3. get Polar image (R-Theta) ---
            self.head.sonar.setImageType(BlueviewCore.BVTHEAD_IMAGE_RTHETA)
            mag_polar = ping_obj.getMagImage()
            w_p, h_p = mag_polar.getWidth(), mag_polar.getHeight()
            pixel_ptr_p = mag_polar.getBits()
            data_ptr_p = cast(pixel_ptr_p, POINTER(c_uint16))
            img_polar = np.ctypeslib.as_array(data_ptr_p, shape=(h_p, w_p)).copy()
            
            # --- 4. get Cartesian image (XY - SDK Fan) ---
            self.head.sonar.setImageType(BlueviewCore.BVTHEAD_IMAGE_XY)
            mag_fan = ping_obj.getMagImage()
            w_f, h_f = mag_fan.getWidth(), mag_fan.getHeight()
            pixel_ptr_f = mag_fan.getBits()
            data_ptr_f = cast(pixel_ptr_f, POINTER(c_uint16))
            img_fan = np.ctypeslib.as_array(data_ptr_f, shape=(h_f, w_f)).copy()
            
            frame = SonarFrame(img_polar=img_polar, img_fan=img_fan, iping=ping_idx)
            
            # --- 5. range and offset ---
            range_tot = self.head.getStopRange()
            offset = self.head.getStartRange()
            
            # --- 6. get_fov_angle from fan image ---
            min_a = mag_fan.bvt.BVTMagImage_GetFOVMinAngle(mag_fan.magImage)
            max_a = mag_fan.bvt.BVTMagImage_GetFOVMaxAngle(mag_fan.magImage)
            theta_ouv = abs(max_a - min_a)
            
            # --- 7. dx, dy calculation ---
            dx = (range_tot - offset) / h_p if h_p > 0 and (range_tot - offset) > 0 \
                 else float(self.cfg.polar.resol if self.cfg else 0.05)
            dy = dx
            theta = np.linspace(min_a, max_a, w_p).astype(np.float32)
            
            # --- 8. FileInfo ---
            range_tot = range_tot if range_tot > 0 else float(self.cfg.polar.range_tot if self.cfg else 30.0)
            offset = offset if offset >= 0  else float(self.cfg.polar.offset if self.cfg else 0.5)
            theta_ouv = float(theta_ouv) if theta_ouv > 0 else float(self.cfg.polar.theta_ouv if self.cfg else 45.0)
            info = FileInfo(
                nbPings=10000, 
                nbvoies=w_p, 
                nbrange=h_p, 
                range_tot=range_tot, 
                offset=offset, 
                dx=float(dx), 
                dy=float(dy), 
                theta_ouv=theta_ouv,
                theta=theta
            )
            
            return frame, info, ts
            
        except Exception as e:
            print(f"[blueview] Error getting ping: {e}")
            return None, None, None

if __name__ == "__main__":
    from pathlib import Path
    LIB_PATH =  "/home/s100/Helios_deployment/blueview_ros/blueview_ros/sdk/libbvtsdk.so.3.5.0"
    source = LiveSonarSource("10.43.20.29", LIB_PATH)
    
    if source.connect():
        # test
        source.select_head(2250)
        source.set_range(0.5, 20.0)
        
        # test
        for i in range(10):
            f, info, ts = source.get_ping(i)
            if f is not None:
                print(f"Received Ping #{f.iping} - Max Range: {info.range_tot}m")
            time.sleep(0.1)