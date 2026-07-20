#!/usr/bin/env python3
import sys
import os
from pathlib import Path
import rclpy
from rclpy.node import Node
from blueview_msg.msg import SonarInfo, GnssInfo
from sensor_msgs.msg import Image
import numpy as np
PACKAGE_ROOT = Path(__file__).parent.parent
CORE_PATH = str(PACKAGE_ROOT / "core")
if CORE_PATH not in sys.path:
    sys.path.append(CORE_PATH)
from config import cfg_data, config_path
from sources.raw_file_source import RawFileSource

class MockCfg:
    class Sub: pass
    # --- 1. initialize variables ---
    def __init__(self, folder, son, bin, txt):
        self.raw = self.Sub()
        self.raw.loc = folder
        self.raw.son_fic = son
        self.raw.bin_fic = bin
        self.raw.txt_fic = txt
        self.raw.iping_deb_ProV = cfg_data.raw.iping_deb_ProV
        self.raw.iping_fin_ProV = cfg_data.raw.iping_fin_ProV
        self.raw.pas = cfg_data.raw.pas
        self.raw.head_index = None
        self.polar = self.Sub()
        self.polar.theta_ouv = 130.0

class FileNode(Node):
    def __init__(self):
        super().__init__('blueview_file_republish_node')
        # --- 2. declare parameters (defaulting to settings.yaml) ---
        default_folder = str(config_path(cfg_data.raw.loc))
        default_son    = str(cfg_data.raw.son_fic)
        default_bin    = str(cfg_data.raw.bin_fic)
        default_txt    = str(cfg_data.raw.txt_fic)
        default_rate   = float(getattr(cfg_data.raw, 'rate', 1.0))

        self.declare_parameters(namespace='', parameters=[
            ('folder', default_folder), 
            ('son', default_son), 
            ('bin', default_bin), 
            ('txt', default_txt),
            #@@@@ ping rate (Hz) modify here@@@
            ('rate', default_rate)
        ])
        # --- 3. load file source ---
        try:
            cfg = MockCfg(
                self.get_parameter('folder').value,
                self.get_parameter('son').value,
                self.get_parameter('bin').value,
                self.get_parameter('txt').value
            )
            self.source = RawFileSource(cfg)
            self.source.open()
            self.get_logger().info('[republish] RawFileSource loaded and synchronized.')
        except Exception as e:
            self.get_logger().error(f'[republish] Initialization Failed: {e}')
            return
        # --- 4. create publishers ---
        self.sonar_pub = self.create_publisher(SonarInfo, 'sonar/info', 20000)
        self.image_pub = self.create_publisher(Image, 'sonar/image_raw', 20000)
        self.gnss_pub = self.create_publisher(GnssInfo, 'gnss/info', 20000)
        
        self.current_idx = int(cfg.raw.iping_deb_ProV)
        self.end_idx     = int(cfg.raw.iping_fin_ProV)
        self.timer = self.create_timer(1.0/self.get_parameter('rate').value, self.timer_callback)

    def timer_callback(self):
        # --- 5. check end of data ---
        if self.current_idx > self.end_idx:
            self.get_logger().info(f'[republish] Finish: {self.current_idx - 1} pings done (reached end_idx).')
            self.timer.cancel()
            return
        # --- 6. get synced packet ---
        frame, nav = self.source.get_synced_packet(self.current_idx)
        
        if frame is None or nav is None:
            self.get_logger().info('[republish] Finish: End of data reached.')
            self.timer.cancel()
            return
        # --- 7. get current time ---
        now = self.get_clock().now().to_msg()

        # --- 8. SonarInfo publish ---
        s_msg = SonarInfo()
        s_msg.header.stamp = now
        s_msg.data = frame.img.flatten().tolist()
        s_msg.nbrange, s_msg.nbvoies = frame.img.shape
        s_msg.range_tot = float(self.source.info.range_tot)
        s_msg.offset = float(self.source.info.offset)
        s_msg.dx = float(self.source.info.dx)
        s_msg.dy = float(self.source.info.dy)
        s_msg.theta_ouv = float(self.source.info.theta_ouv)
        self.sonar_pub.publish(s_msg)

        # --- 9. sensor_msgs/Image publish ---
        img_array = frame.img.copy()
        # 0-255 scaling
        img_max = img_array.max()
        if img_max > 0:
            img_8bit = (img_array / img_max * 255).astype(np.uint8)
        else:
            img_8bit = img_array.astype(np.uint8)
            
        i_msg = Image()
        i_msg.header.stamp = now
        i_msg.header.frame_id = 'sonar_link'
        i_msg.height, i_msg.width = img_8bit.shape
        i_msg.encoding = 'mono8'
        i_msg.is_bigendian = False
        i_msg.step = i_msg.width
        i_msg.data = img_8bit.tobytes()
        self.image_pub.publish(i_msg)

        # --- 10. GnssInfo publish ---
        g_msg = GnssInfo()
        g_msg.header.stamp = now
        g_msg.latitude = float(nav['lat_ROV'])
        g_msg.longitude = float(nav['lon_ROV'])
        g_msg.yaw = float(nav['cap_ROV'])
        g_msg.vn        = float(nav.get('vn_ROV', 0.0))
        g_msg.ve        = float(nav.get('ve_ROV', 0.0))
        g_msg.vd        = float(nav.get('vd_ROV', 0.0))
        self.gnss_pub.publish(g_msg)

        # --- 11. progress log ---
        if self.current_idx % 10 == 0: # every 10 pings
            self.get_logger().info(f'>> Publishing Ping #{self.current_idx} | Lat: {g_msg.latitude:.6f}, Yaw: {g_msg.yaw:.2f}')

        self.current_idx += 1

def main(args=None):
    rclpy.init(args=args)
    node = FileNode()
    if hasattr(node, 'source'):
        rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
