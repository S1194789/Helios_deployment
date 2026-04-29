#!/usr/bin/env python3
import sys
import os
from pathlib import Path

import rclpy
from rclpy.node import Node
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Header

# ROS 2 custom messages
from blueview_msg.msg import SonarInfo, GnssInfo, SonarResult

# 1. core path
CORE_PATH = "/home/s100/Helios_deployment/blueview_ros/blueview_ros/core"
if CORE_PATH not in sys.path:
    sys.path.append(CORE_PATH)

from main_realtime import RealtimePipeline
from sources.sonar_frame import FileInfo, SonarFrame
from config import cfg_data

class ProcessingNode(Node):
    def __init__(self):
        super().__init__('blueview_processing_node')
        
        # 1. initialize
        self.get_logger().info("[Processing Node] Initializing...")
        self.processor = RealtimePipeline(cfg_data)
        
        # 2. subscriber
        self.sonar_sub = Subscriber(self, SonarInfo, 'sonar/info')
        self.gnss_sub = Subscriber(self, GnssInfo, 'gnss/info')
        # 3. syncronize
        self.ts = ApproximateTimeSynchronizer(
            [self.sonar_sub, self.gnss_sub], queue_size=30, slop=0.5
        )
        self.ts.registerCallback(self.sync_callback)
        
        # 4. publisher
        self.result_pub    = self.create_publisher(SonarResult, 'sonar/result', 10)
        self.mosaic_pub    = self.create_publisher(Image, 'sonar/result/mosaic', 10)
        self.detection_pub = self.create_publisher(Image, 'sonar/result/detection', 10)
        

    def ndarray_to_image(self, arr: np.ndarray, header: Header) -> Image:
        if arr is None:
            return Image()
        arr32 = arr.astype(np.float32)
        msg = Image()
        msg.header = header
        msg.height, msg.width = arr32.shape[:2]
        msg.encoding = "32FC1"
        msg.is_bigendian = False
        msg.step = msg.width * 4
        msg.data = arr32.tobytes()
        return msg

    def sync_callback(self, sonar_msg: SonarInfo, gnss_msg: GnssInfo):
        try:
            # ----- 1. input data formatting -----
            img_raw = np.array(sonar_msg.data, dtype=np.float32).reshape(
                sonar_msg.nbrange, sonar_msg.nbvoies
            )
            frame = SonarFrame(img=img_raw, iping=self.processor.iping)

            info = FileInfo(
                nbPings=1,
                nbvoies=sonar_msg.nbvoies,
                nbrange=sonar_msg.nbrange,
                range_tot=sonar_msg.range_tot,
                offset=sonar_msg.offset,
                dx=sonar_msg.dx,
                dy=sonar_msg.dy,
                theta_ouv=sonar_msg.theta_ouv,
                flag_theta_irregulier=False,
                theta=None
            )

            nav_data = {
                'lat_ROV': gnss_msg.latitude,
                'lon_ROV': gnss_msg.longitude,
                'cap_ROV': gnss_msg.yaw,
                'vn_ROV':  gnss_msg.vn,
                've_ROV':  gnss_msg.ve,
                'vd_ROV':  gnss_msg.vd
            }

            # ----- 2. processing -----
            res = self.processor.process_ping(info, frame, nav_data)

            if res is None:  # fill buffer
                return

            # ----- 3. result message -----
            res_msg = SonarResult()
            res_msg.header          = sonar_msg.header
            res_msg.header.frame_id = "sonar_link"
            #img 
            res_msg.mosaic    = self.ndarray_to_image(res['img_son_display'], res_msg.header)
            res_msg.detection = self.ndarray_to_image(res['img_det_display'], res_msg.header)
            # data
            res_msg.iping   = int(res['iping'])
            res_msg.ddmin   = float(res['ddmin'])
            res_msg.flag_ok = int(res['flag_OK'])

            def to_float_list(val):
                if isinstance(val, np.ndarray):
                    return val.flatten().astype(np.float32).tolist()
                return []

            res_msg.cc2         = to_float_list(res.get('cc2'))
            res_msg.bb2         = to_float_list(res.get('bb2'))
            res_msg.tracked     = to_float_list(res.get('tracked'))
            res_msg.x_cable_img = to_float_list(res.get('x_cable_img'))
            res_msg.y_cable_img = to_float_list(res.get('y_cable_img'))

            res_msg.x_fls   = float(res['x_fls'])
            res_msg.y_fls   = float(res['y_fls'])
            res_msg.yaw_fls = float(res['yaw_fls'])
            res_msg.lat_cable = float(res.get('lat_cable', 0.0))
            res_msg.lon_cable = float(res.get('lon_cable', 0.0))
            # ----- 4. publish -----
            self.result_pub.publish(res_msg)
            self.mosaic_pub.publish(res_msg.mosaic)
            self.detection_pub.publish(res_msg.detection)

            # # [Step 4] dx velocity log
            # v_h = float(np.sqrt(gnss_msg.vn**2 + gnss_msg.ve**2))  # 수평속도 m/s
            # dx  = float(sonar_msg.dx) if sonar_msg.dx > 0 else 0.05
            # T_sec = 1.0
            # travel = v_h * T_sec 
            # self.get_logger().info(
            #         f"[dx velocity] travel={travel:.4f}m, dx={dx:.4f}m "
            #         f"(v={v_h:.3f}m/s, T={T_sec*1000:.1f}ms)"
            # )

        except Exception as e:
            self.get_logger().error(f"Error in ProcessingNode: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())


def main(args=None):
    rclpy.init(args=args)
    node = ProcessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.processor.save_kml("/tmp/cable_detections_realtime.kml")
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()