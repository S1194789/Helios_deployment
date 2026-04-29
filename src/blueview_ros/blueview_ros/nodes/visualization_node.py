#!/usr/bin/env python3
import sys
from pathlib import Path

import rclpy
from rclpy.node import Node
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import matplotlib.pyplot as plt
from sensor_msgs.msg import Image
from blueview_msg.msg import SonarInfo, SonarResult

CORE_PATH = "/home/s100/Helios_deployment/blueview_ros/blueview_ros/core"
if CORE_PATH not in sys.path:
    sys.path.append(CORE_PATH)
from config import ConfigLoader
from visualization.sonar_viewer import SonarViewerRealtime, write_kml
import time


class VisualizationNode(Node):
    def __init__(self):
        super().__init__('blueview_visualization_node')
        cfg = ConfigLoader().cfg
        self.viewer = SonarViewerRealtime(
            cable_coords=list(cfg.navigation.latlonCable),
            zoom_margin=3.0,
            flag_map=cfg.visualization.flag_map
        )
        self.init_draw = False

        self.info_sub   = Subscriber(self, SonarInfo,   'sonar/info')
        self.result_sub = Subscriber(self, SonarResult, 'sonar/result')

        self.ts = ApproximateTimeSynchronizer(
            [self.info_sub, self.result_sub], queue_size=30, slop=0.5
        )
        self.ts.registerCallback(self.sync_callback)

    def sync_callback(self, info_msg: SonarInfo, res_msg: SonarResult):
        if self.init_draw:
            return

        try:
            self.init_draw = True
            # t0 = time.perf_counter()

            img_mos = np.frombuffer(res_msg.mosaic.data, dtype=np.float32).reshape(res_msg.mosaic.height, res_msg.mosaic.width) if res_msg.mosaic.data else None
            img_det = np.frombuffer(res_msg.detection.data, dtype=np.float32).reshape(res_msg.detection.height, res_msg.detection.width) if res_msg.detection.data else None
            
            # t1 = time.perf_counter()
            

            result_dict = {
                'img_son_display': img_mos,
                'img_det_display': img_det,
                'iping'          : res_msg.iping,
                'idetec'         : res_msg.iping,
                'flag_OK'        : res_msg.flag_ok,
                'ddmin'          : res_msg.ddmin,
                'dx'             : info_msg.dx if info_msg.dx > 0 else 0.01,
                'cc2'    : np.array(res_msg.cc2).reshape((-1, 2))    if res_msg.cc2     else np.array([]),
                'bb2'    : np.array(res_msg.bb2).reshape((-1, 4))    if res_msg.bb2     else np.array([]),
                'tracked': np.array(res_msg.tracked).reshape((-1, 2)) if res_msg.tracked else np.array([]),
                'x_cable_img': np.array(res_msg.x_cable_img) if res_msg.x_cable_img else None,
                'y_cable_img': np.array(res_msg.y_cable_img) if res_msg.y_cable_img else None,
            }

            if plt.fignum_exists(self.viewer.fig.number):
                self.viewer.update(result_dict)
                if res_msg.flag_ok == 1 and res_msg.lat_cable != 0.0:
                    self.viewer.add_detection(res_msg.lat_cable, res_msg.lon_cable)
                # t2 = time.perf_counter()
                # render every 10 pings
                if res_msg.iping % 10 == 0:
                    self.viewer.flush_detections()
                # t3 = time.perf_counter()
            #     self.get_logger().info(
            #     f"[viz] imgparse={1000*(t1-t0):.0f}ms  "
            #     f"render={1000*(t2-t1):.0f}ms  "
            #     f"total={1000*(t3-t0):.0f}ms"
            # )
            else:
                self.get_logger().warn("[visualization] SonarViewer window is closed.")
                rclpy.shutdown()

        except Exception as e:
            self.get_logger().error(f"[visualization] Error: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
        finally:
            self.init_draw = False


def main(args=None):
    rclpy.init(args=args)
    node = VisualizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        plt.close('all')
        rclpy.shutdown()


if __name__ == '__main__':
    main()