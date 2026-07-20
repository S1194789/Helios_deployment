#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Header
import cv2

# ROS 2 custom messages
from blueview_msg.msg import SonarInfo, GnssInfo, SonarResult

from blueview_ros.core.main_realtime import RealtimePipeline
from blueview_ros.core.sources.sonar_frame import FileInfo, SonarFrame
from blueview_ros.core.config import cfg_data

import queue
import threading
import bisect


class ProcessingNode(Node):
    def __init__(self):
        super().__init__('blueview_processing_node')
        
        # ----- 1. Initialize core pipeline -----
        self.get_logger().info("[Processing Node] Initializing with GNSS interpolation...")
        self.processor = RealtimePipeline(cfg_data)
        
        caxis = getattr(cfg_data.visualization, 'caxis_lim', [0.0, 3000.0])
        self.vmin = float(caxis[0])
        self.vmax = float(caxis[1])
        
        # Thread-safe queue for sonar
        self.job_queue = queue.Queue()
        
        # GNSS history and lock
        self.gnss_history = []
        self.history_lock = threading.Lock()
        
        self.is_shutting_down = False
        
        # Start worker thread
        self.worker_thread = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker_thread.start()
        
        # ----- 2. Subscribe to sonar and GNSS -----s
        self.sonar_sub = self.create_subscription(SonarInfo, 'sonar/info', self.sonar_callback, 200)
        self.gnss_sub  = self.create_subscription(GnssInfo, 'gnss/info', self.gnss_callback, 2000)
        
        # ----- 3. Publish processing results -----
        self.result_pub    = self.create_publisher(SonarResult, 'sonar/result', 10)
        self.mosaic_pub    = self.create_publisher(Image, 'sonar/result/mosaic', 10)
        self.detection_pub = self.create_publisher(Image, 'sonar/result/detection', 10)

        self.last_recv_time = self.get_clock().now()
        self.idle_logged = False
        self.idle_timer = self.create_timer(2.0, self.check_idle)
        self.first_process_started = False
        self.last_gnss_recv_time = self.get_clock().now()

        # FPS monitoring
        self.last_recv_fps_time = self.get_clock().now()
        self.recv_ping_count = 0
        self.last_proc_fps_time = self.get_clock().now()
        self.proc_ping_count = 0


    def check_idle(self):
        if self.job_queue.empty():
            now = self.get_clock().now()
            diff_sec = (now - self.last_recv_time).nanoseconds * 1e-9
            if diff_sec > 5.0:
                if not self.idle_logged:
                    if self.processor.iping > 10:
                        self.get_logger().info("\n==================================================")
                        self.get_logger().info(f"✅ Processing Complete! All {self.processor.iping} pings processed successfully.")
                        self.get_logger().info("You can safely press Ctrl+C to save KML and plots.")
                        self.get_logger().info("==================================================\n")
                    self.idle_logged = True
            else:
                self.idle_logged = False

    def ndarray_to_image(self, arr: np.ndarray, header: Header) -> Image:
        if arr is None or arr.size == 0:
            return Image()
        h_orig, w_orig = arr.shape[:2]
        if w_orig == 0 or h_orig == 0:
            return Image()
        if arr.dtype == np.uint8:
            arr8 = arr
        else:
            scale_val = 255.0 / (self.vmax - self.vmin)
            arr8 = np.clip((arr - self.vmin) * scale_val, 0, 255).astype(np.uint8)
        msg = Image()
        msg.header = header
        msg.height, msg.width = arr8.shape[:2]
        msg.encoding = "mono8"
        msg.is_bigendian = False
        msg.step = msg.width
        msg.data = arr8.tobytes()
        return msg

    @staticmethod
    def to_float_list(val) -> list:
        if isinstance(val, np.ndarray):
            return val.flatten().astype(np.float32).tolist()
        return []

    def gnss_callback(self, msg: GnssInfo):
        self.last_gnss_recv_time = self.get_clock().now()
        gnss_latency = float(getattr(cfg_data.navigation, 'gnss_latency', 0.0))
        t_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 - gnss_latency
        data = {
            'time': t_sec,
            'latitude': msg.latitude,
            'longitude': msg.longitude,
            'yaw': msg.yaw,
            'vn': msg.vn,
            've': msg.ve,
            'vd': msg.vd
        }
        with self.history_lock:
            self.gnss_history.append(data)
            self.gnss_history.sort(key=lambda x: x['time'])
            # Large safeguard to prevent infinite growth if sonar node is not running
            if len(self.gnss_history) > 100000:
                self.gnss_history.pop(0)


    def sonar_callback(self, msg: SonarInfo):
        # Push raw sonar message to queue
        self.last_recv_time = self.get_clock().now()
        self.job_queue.put(msg)

        self.recv_ping_count += 1
        now_time = self.get_clock().now()
        dt = (now_time - self.last_recv_fps_time).nanoseconds / 1e9
        if dt >= 3.0:
            fps = self.recv_ping_count / dt
            self.get_logger().info(f"[processing_node] Message Receive Rate: {fps:.2f} Hz | Queue size: {self.job_queue.qsize()}")
            self.recv_ping_count = 0
            self.last_recv_fps_time = now_time


    def worker_loop(self):
        # ----- 4. Process queue asynchronously -----
        while (rclpy.ok() and not self.is_shutting_down) or not self.job_queue.empty():
            try:
                sonar_msg = self.job_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                t_sonar = sonar_msg.header.stamp.sec + sonar_msg.header.stamp.nanosec * 1e-9
                
                # Wait for GNSS history to catch up to t_sonar (up to 1.0 second timeout)
                import time
                wait_start = time.perf_counter()
                
                # Check if we have received any GNSS messages yet
                has_gnss = False
                with self.history_lock:
                    if len(self.gnss_history) > 0:
                        has_gnss = True

                if has_gnss:
                    while rclpy.ok():
                        with self.history_lock:
                            if len(self.gnss_history) > 0 and self.gnss_history[-1]['time'] >= t_sonar:
                                break
                        if time.perf_counter() - wait_start > 1.0:
                            break
                        time.sleep(0.01)

                # Find matching GNSS records
                gnss1, gnss2 = None, None
                with self.history_lock:
                    history = list(self.gnss_history)
                
                if len(history) > 0:
                    idx = bisect.bisect_left(history, t_sonar, key=lambda x: x['time'])
                    if idx == 0:
                        gnss1 = history[0]
                        gnss2 = history[0]
                    elif idx == len(history):
                        gnss1 = history[-1]
                        gnss2 = history[-1]
                    else:
                        gnss1 = history[idx-1]
                        gnss2 = history[idx]

                
                # Perform linear interpolation or use nearest fallback
                if gnss1 and gnss2 and gnss1['time'] != gnss2['time']:
                    t1, t2 = gnss1['time'], gnss2['time']
                    ratio = (t_sonar - t1) / (t2 - t1)
                    
                    lat = gnss1['latitude'] + ratio * (gnss2['latitude'] - gnss1['latitude'])
                    lon = gnss1['longitude'] + ratio * (gnss2['longitude'] - gnss1['longitude'])
                    
                    # Yaw interpolation handling wrap-around (degrees)
                    yaw1 = gnss1['yaw']
                    yaw2 = gnss2['yaw']
                    diff = (yaw2 - yaw1 + 180.0) % 360.0 - 180.0
                    yaw = yaw1 + ratio * diff
                    
                    vn = gnss1['vn'] + ratio * (gnss2['vn'] - gnss1['vn'])
                    ve = gnss1['ve'] + ratio * (gnss2['ve'] - gnss1['ve'])
                    vd = gnss1['vd'] + ratio * (gnss2['vd'] - gnss1['vd'])
                elif gnss1:
                    lat = gnss1['latitude']
                    lon = gnss1['longitude']
                    yaw = gnss1['yaw']
                    vn = gnss1['vn']
                    ve = gnss1['ve']
                    vd = gnss1['vd']
                else:
                    self.get_logger().warn("[Processing Node] No GNSS history available. Skipping frame.")
                    continue

                # Clean up GNSS history that is older than t_sonar - 10.0
                cutoff_time = t_sonar - 10.0
                with self.history_lock:
                    while len(self.gnss_history) > 100 and self.gnss_history[0]['time'] < cutoff_time:
                        self.gnss_history.pop(0)

                # Check for NaN in GNSS data and use fallback cable coordinates

                import math
                if math.isnan(lat) or math.isnan(lon):
                    self.get_logger().warn("[Processing Node] GNSS coordinates are NaN (no lock). Using fallback cable coordinates.")
                    try:
                        lat = float(cfg_data.navigation.latlonCable[0][0])
                        lon = float(cfg_data.navigation.latlonCable[0][1])
                    except Exception:
                        lat = 48.492123690009365
                        lon = -4.503754128048398
                
                if math.isnan(yaw):
                    yaw = 0.0
                if math.isnan(vn): vn = 0.0
                if math.isnan(ve): ve = 0.0
                if math.isnan(vd): vd = 0.0


                # Format sonar data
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
                    'lat_ROV': lat,
                    'lon_ROV': lon,
                    'cap_ROV': yaw,
                    'vn_ROV':  vn,
                    've_ROV':  ve,
                    'vd_ROV':  vd
                }

                # Print startup message on the first processed frame
                if not self.first_process_started:
                    #self.get_logger().info("\n==================================================")
                    self.get_logger().info("\nGNSS Connected & Processing Started successfully!\n")
                    #self.get_logger().info("==================================================\n")
                    self.first_process_started = True

                # Run processing pipeline
                res = self.processor.process_ping(info, frame, nav_data)

                if res is None:
                    continue

                # Publish result messages
                res_msg = SonarResult()
                res_msg.header          = sonar_msg.header
                res_msg.header.frame_id = "sonar_link"
                res_msg.mosaic    = self.ndarray_to_image(res['img_son_display'], res_msg.header)
                res_msg.detection = self.ndarray_to_image(res['img_det_display'], res_msg.header)
                
                res_msg.sonar_pixel_x = float(res['img_son_display'].shape[1])
                res_msg.sonar_pixel_y = float(res['img_son_display'].shape[0])
                
                res_msg.iping   = int(res['iping'])
                res_msg.ddmin   = float(res['ddmin'])
                res_msg.flag_ok = int(res['flag_OK'])

                res_msg.cc2         = self.to_float_list(res.get('cc2'))
                res_msg.bb2         = self.to_float_list(res.get('bb2'))
                res_msg.tracked     = self.to_float_list(res.get('tracked'))
                res_msg.x_cable_img = self.to_float_list(res.get('x_cable_img'))
                res_msg.y_cable_img = self.to_float_list(res.get('y_cable_img'))

                contours = res.get('contours')
                contours_flat = []
                if contours:
                    for cnt in contours:
                        pts = cnt.reshape(-1, 2)
                        contours_flat.append(float(len(pts)))
                        for pt in pts:
                            contours_flat.append(float(pt[0]))
                            contours_flat.append(float(pt[1]))
                res_msg.contours_flat = contours_flat

                res_msg.x_fls   = float(res['x_fls'])
                res_msg.y_fls   = float(res['y_fls'])
                res_msg.yaw_fls = float(res['yaw_fls'])
                res_msg.lat_cable = float(res.get('lat_cable', 0.0))
                res_msg.lon_cable = float(res.get('lon_cable', 0.0))


                if not self.is_shutting_down and rclpy.ok():
                    self.result_pub.publish(res_msg)
                    self.mosaic_pub.publish(res_msg.mosaic)
                    self.detection_pub.publish(res_msg.detection)

                self.proc_ping_count += 1
                
                # Check actual rate, using python print if shutting down to avoid rosout context error
                now_time = self.get_clock().now() if rclpy.ok() else None
                if now_time is not None:
                    dt = (now_time - self.last_proc_fps_time).nanoseconds / 1e9
                    if dt >= 3.0:
                        fps = self.proc_ping_count / dt
                        if not self.is_shutting_down:
                            self.get_logger().info(f"[processing_node] Actual Processing Rate: {fps:.2f} Hz")
                        else:
                            print(f"[processing_node] Actual Processing Rate: {fps:.2f} Hz")
                        self.proc_ping_count = 0
                        self.last_proc_fps_time = now_time

            except Exception as e:
                # Log only if ROS context is alive and we are not shutting down
                if not self.is_shutting_down and rclpy.ok():
                    self.get_logger().error(f"Error in Worker Thread: {e}")
                    import traceback
                    self.get_logger().error(traceback.format_exc())
                else:
                    print(f"Error in Worker Thread during shutdown: {e}")
            finally:
                self.job_queue.task_done()


def main(args=None):
    rclpy.init(args=args)
    node = ProcessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print(f"\n[Processing Node] Ctrl+C detected! Processing remaining {node.job_queue.qsize()} pings in the queue. Please wait...")
    finally:
        # Finish pending queue tasks before saving results
        node.is_shutting_down = True
        try:
            node.job_queue.join()
        except KeyboardInterrupt:
            pass
        # Save PNG, TXT, KML to save_temp folder
        try:
            node.worker_thread.join(timeout=2.0)
        except Exception:
            pass
        node.processor.save_all_results(out_dir="save_temp")
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass

if __name__ == '__main__':
    main()