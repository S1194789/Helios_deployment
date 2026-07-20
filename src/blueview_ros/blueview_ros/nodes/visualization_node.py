#!/usr/bin/env python3
import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'  # Fix Qt wayland plugin issue

import sys
import queue
from pathlib import Path

import rclpy
from rclpy.node import Node
import numpy as np
from blueview_msg.msg import SonarInfo, SonarResult

CORE_PATH = str(Path(__file__).parent.parent / "core")
if CORE_PATH not in sys.path:
    sys.path.append(CORE_PATH)
from config import ConfigLoader
from visualization.sonar_viewer import SonarViewerRealtime
import cv2


class VisualizationNode(Node):
    def __init__(self):
        super().__init__('blueview_visualization_node')
        # ----- 1. Initialize viewer -----
        cfg = ConfigLoader().cfg
        self.viewer = SonarViewerRealtime(
            cfg=cfg,
            cable_coords=list(cfg.navigation.latlonCable),
            zoom_margin=3.0
        )
        self.dx = float(cfg.polar.resol)
        self.result_queue = queue.Queue()

        # ----- 2. Subscribe to sonar data -----
        self.info_sub = self.create_subscription(
            SonarInfo, 'sonar/info', self.info_callback, 500
        )
        self.result_sub = self.create_subscription(
            SonarResult, 'sonar/result', self.result_callback, 500
        )

    def info_callback(self, msg: SonarInfo):
        if msg.dx > 0:
            self.dx = msg.dx

    def result_callback(self, res_msg: SonarResult):
        if res_msg.iping % 100 == 0:
            self.get_logger().info(f"[visualization] Received result for iping {res_msg.iping}")
        try:
            # Debug: Check image data (Only print every 100 pings)
            # if res_msg.iping % 100 == 0:
            #     if res_msg.mosaic.data:
            #         self.get_logger().info(f"[DEBUG] mosaic: {len(res_msg.mosaic.data)} bytes, shape={res_msg.mosaic.height}x{res_msg.mosaic.width}")
            #     else:
            #         self.get_logger().warn(f"[DEBUG] mosaic.data is EMPTY!")

            #     if res_msg.detection.data:
            #         self.get_logger().info(f"[DEBUG] detection: {len(res_msg.detection.data)} bytes, shape={res_msg.detection.height}x{res_msg.detection.width}")
            #     else:
            #         self.get_logger().warn(f"[DEBUG] detection.data is EMPTY!")

            img_mos = None
            if res_msg.mosaic.data is not None and len(res_msg.mosaic.data) > 0:
                expected_size = res_msg.mosaic.height * res_msg.mosaic.width
                if len(res_msg.mosaic.data) == expected_size * 4:
                    img_mos = np.frombuffer(res_msg.mosaic.data, dtype=np.float32).reshape(res_msg.mosaic.height, res_msg.mosaic.width)
                else:
                    img_mos = np.frombuffer(res_msg.mosaic.data, dtype=np.uint8).reshape(res_msg.mosaic.height, res_msg.mosaic.width)

            img_det = None
            if res_msg.detection.data is not None and len(res_msg.detection.data) > 0:
                expected_size = res_msg.detection.height * res_msg.detection.width
                if len(res_msg.detection.data) == expected_size * 4:
                    img_det = np.frombuffer(res_msg.detection.data, dtype=np.float32).reshape(res_msg.detection.height, res_msg.detection.width)
                else:
                    img_det = np.frombuffer(res_msg.detection.data, dtype=np.uint8).reshape(res_msg.detection.height, res_msg.detection.width)
            
            contours = []
            contours_flat = getattr(res_msg, 'contours_flat', [])
            if contours_flat is not None and len(contours_flat) > 0:
                idx = 0
                n_flat = len(contours_flat)
                while idx < n_flat:
                    n_pts = int(contours_flat[idx])
                    idx += 1
                    pts = []
                    for _ in range(n_pts):
                        pts.append([contours_flat[idx], contours_flat[idx+1]])
                        idx += 2
                    contours.append(np.array(pts, dtype=np.int32).reshape(-1, 1, 2))

            result_dict = {
                'img_son_display': img_mos,
                'img_det_display': img_det,
                'iping'          : res_msg.iping,
                'idetec'         : res_msg.iping,
                'flag_OK'        : res_msg.flag_ok,
                'ddmin'          : res_msg.ddmin,
                'dx'             : self.dx,
                'cc2'    : np.array(res_msg.cc2).reshape((-1, 2))    if res_msg.cc2     else np.array([]),
                'bb2'    : np.array(res_msg.bb2).reshape((-1, 4))    if res_msg.bb2     else np.array([]),
                'contours': contours,
                'tracked': np.array(res_msg.tracked).reshape((-1, 2)) if res_msg.tracked else np.array([]),
                'x_cable_img': np.array(res_msg.x_cable_img) if res_msg.x_cable_img else None,
                'y_cable_img': np.array(res_msg.y_cable_img) if res_msg.y_cable_img else None,
                'lat_cable': res_msg.lat_cable,
                'lon_cable': res_msg.lon_cable,
                'orig_width': res_msg.sonar_pixel_x,
                'orig_height': res_msg.sonar_pixel_y,
            }
            self.result_queue.put(result_dict)
        except Exception as e:
            self.get_logger().error(f"[visualization] Error parsing message: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())

    def draw_frame(self, r):
        if r['iping'] % 200 == 0:
            self.get_logger().info(f"Called for iping={r['iping']}")
            # self.get_logger().info(f"img_son_display type: {type(r.get('img_son_display'))}, img_det_display type: {type(r.get('img_det_display'))}")
        self.viewer.update(r)
        if r['flag_OK'] == 1 and r['lat_cable'] != 0.0:
            self.viewer.add_detection(r['lat_cable'], r['lon_cable'])
        if r['iping'] % 10 == 0:
            self.viewer.flush_detections()


def main(args=None):
    rclpy.init(args=args)
    node = VisualizationNode()
    
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    
    try:
        # ----- 3. Spin and update viewer -----
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.005)
            
            if not node.result_queue.empty():
                r = node.result_queue.get()
                node.draw_frame(r)
                cv2.waitKey(30)
            else:
                cv2.waitKey(1)
            
            is_visible = True
            try:
                if getattr(node.viewer, '_window_initialized', False):
                    prop = cv2.getWindowProperty("Helios live Viewer", cv2.WND_PROP_VISIBLE)
                    if prop < 1:
                        is_visible = False
            except Exception:
                pass
                
            if not is_visible:
                node.get_logger().warn("[visualization] SonarViewer window was closed. Stopping node.")
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()