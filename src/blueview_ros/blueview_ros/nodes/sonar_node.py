#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from blueview_msg.msg import SonarInfo
from blueview_msg.srv import SetFrequency, SetRange
from sensor_msgs.msg import Image
import numpy as np
from pathlib import Path
from blueview_ros.core.config import cfg_data  
from blueview_ros.drivers.live_sonar import LiveSonarSource

import blueview_ros.sdk as _sdk_pkg
import threading
import time
_DEFAULT_LIB_PATH = str(Path(_sdk_pkg.__file__).resolve().parent / 'libbvtsdk.so.3.5.0')

class SonarNode(Node):
    def __init__(self):
        super().__init__('blueview_sonar_node')

        # ----- 1. Declare parameters -----
        yaml_scale = int(getattr(cfg_data.polar, 'downsample_scale', 2))
        self.declare_parameters(
            namespace='',
            parameters=[
                ('ip',          '10.43.20.29'),
                ('lib_path',    _DEFAULT_LIB_PATH),
                ('publish_rate', 20.0),
                ('frequency',    2250), # default value
                ('range_start',  0.248),
                ('range_stop',   10.0),
                ('downsample_scale', yaml_scale),
            ]
        )

        self.ip       = self.get_parameter('ip').value
        self.lib_path = self.get_parameter('lib_path').value
        self.downsample_scale = self.get_parameter('downsample_scale').value
        self.ping_counter = 0

        # ----- 2. Connect to live sonar -----
        self.source = LiveSonarSource(self.ip, self.lib_path,cfg=cfg_data)
        if not self.source.connect():
            self.get_logger().error("[sonarlive] failed to connect")
            return

        # ----- 3. Select active head -----
        available = list(self.source.head_dic.keys())
        
        # get value from launch file or default parameter
        freq = self.get_parameter('frequency').value
        if freq not in available:
            self.get_logger().warn(f"[sonarlive] param freq {freq} not in {available}. Using {available[0]}")
            freq = available[0]

        if not self.source.select_head(freq):
            self.get_logger().error(f"[sonarlive] select_head({freq}) failed")
            return

        # ----- 4. Configure range limits -----
        r_start = self.get_parameter('range_start').value
        r_stop  = self.get_parameter('range_stop').value
        self.source.set_range(r_start, r_stop)
        self.add_on_set_parameters_callback(self.parameter_callback)

        # ----- 5. Setup ROS publishers and timer -----
        self.publisher_ = self.create_publisher(SonarInfo, 'sonar/info',      200)
        self.image_pub  = self.create_publisher(Image,     'sonar/image_raw', 200)
        self.fan_pub    = self.create_publisher(Image,     'sonar/image_fan', 200)

        self.last_fps_time = self.get_clock().now()
        self.ping_count_fps = 0

        # Start continuous blocking acquisition thread (lossless)
        self.acq_thread = threading.Thread(target=self.acq_loop, daemon=True)
        self.acq_thread.start()


        # ----- 6. Setup ROS services -----
        self.srv_frequency = self.create_service(
            SetFrequency,
            'sonar/set_frequency',
            self.set_frequency_callback
        )
        self.srv_range = self.create_service(
            SetRange,
            'sonar/set_range',
            self.set_range_callback
        )

    # ── terminal input helper ─────────────────────────────────────────

    def _ask_choice(self, prompt: str, valid: list, cast):
        """enter → valid, else loop"""
        while True:
            try:
                val = cast(input(prompt).strip())
                if val in valid:
                    return val
                print(f"    ✗ {val} is not in {valid}")
            except (ValueError, EOFError):
                print(f"    ✗ Please enter a valid value {valid}")

    def _ask_float(self, prompt: str, default: float) -> float:
        """enter → default, else float"""
        while True:
            try:
                raw = input(prompt).strip()
                return default if raw == '' else float(raw)
            except (ValueError, EOFError):
                print(f"    ✗ Please enter a valid value {default}")

    # ── runtime parameter callback ────────────────────────────────

    def parameter_callback(self, params):
        freq = self.get_parameter('frequency').value
        start = self.get_parameter('range_start').value
        stop = self.get_parameter('range_stop').value
        
        freq_changed = False
        range_changed = False
        
        for param in params:
            if param.name == 'frequency':
                freq = param.value
                freq_changed = True
            elif param.name == 'range_start':
                start = param.value
                range_changed = True
            elif param.name == 'range_stop':
                stop = param.value
                range_changed = True

        if freq_changed:
            available = list(self.source.head_dic.keys())
            if freq not in available:
                return rclpy.node.SetParametersResult(
                    successful=False, 
                    reason=f"Frequency {freq} not in available heads {available}"
                )
            success = self.source.select_head(freq)
            if not success:
                return rclpy.node.SetParametersResult(
                    successful=False, 
                    reason="Failed to select head"
                )

        if range_changed:
            if start < 0 or stop <= start:
                return rclpy.node.SetParametersResult(
                    successful=False, 
                    reason=f"Invalid range limits: start={start}, stop={stop}"
                )
            success = self.source.set_range(start, stop)
            if not success:
                return rclpy.node.SetParametersResult(
                    successful=False, 
                    reason="Failed to set range"
                )

        return rclpy.node.SetParametersResult(successful=True)

    # ── Service Callbacks ──────────────────────────────────────────

    def set_frequency_callback(self, request, response):
        freq = request.frequency
        self.get_logger().info(f"[sonar_node] Service set_frequency called with: {freq} kHz")
        
        from rclpy.parameter import Parameter
        results = self.set_parameters([Parameter('frequency', Parameter.Type.INTEGER, freq)])
        
        if all(r.successful for r in results):
            response.success = True
            response.message = f"Successfully set frequency to {freq} kHz"
            self.get_logger().info(response.message)
        else:
            response.success = False
            reasons = [r.reason for r in results if not r.successful]
            response.message = f"Failed to set frequency: {'; '.join(reasons)}"
            self.get_logger().error(response.message)
            
        return response

    def set_range_callback(self, request, response):
        start = request.range_start
        stop = request.range_stop
        self.get_logger().info(f"[sonarlive] Service set_range called with: {start}m ~ {stop}m")
        
        from rclpy.parameter import Parameter
        results = self.set_parameters([
            Parameter('range_start', Parameter.Type.DOUBLE, float(start)),
            Parameter('range_stop', Parameter.Type.DOUBLE, float(stop))
        ])
        
        if all(r.successful for r in results):
            response.success = True
            response.message = f"Successfully set range to {start}m ~ {stop}m"
            self.get_logger().info(response.message)
        else:
            response.success = False
            reasons = [r.reason for r in results if not r.successful]
            response.message = f"Failed to set range: {'; '.join(reasons)}"
            self.get_logger().error(response.message)
            
        return response

    def acq_loop(self):
        self.get_logger().info("[sonar_node] Starting continuous lossless acquisition loop...")
        while rclpy.ok():
            try:
                frame, info, ts = self.source.get_ping()
                if frame is None or info is None:
                    time.sleep(0.01)
                    continue
                self.publish_ping(frame, info, ts)
            except Exception as e:
                self.get_logger().error(f"[sonar_node] Error in acquisition loop: {e}")
                time.sleep(0.1)

    def publish_ping(self, frame, info, ts):
        # Calculate actual FPS (receive rate)
        self.ping_count_fps += 1
        now_time = self.get_clock().now()
        dt = (now_time - self.last_fps_time).nanoseconds / 1e9
        if dt >= 3.0:  # Report every 3 seconds
            actual_fps = self.ping_count_fps / dt
            self.get_logger().info(f"[sonar_node] Actual acquisition rate: {actual_fps:.2f} Hz")
            self.ping_count_fps = 0
            self.last_fps_time = now_time


        # SonarInfo
        msg = SonarInfo()
        
        # Jitter-free timestamping using Windows SDK timestamp (ts) aligned to Linux clock
        if ts > 0.0:
            now_sec = now_time.nanoseconds * 1e-9
            current_offset = now_sec - ts
            if not hasattr(self, '_min_clock_offset') or self._min_clock_offset is None:
                self._min_clock_offset = current_offset
            else:
                # Slowly adapt or track the minimum offset to filter out network transmission jitter
                self._min_clock_offset = min(self._min_clock_offset, current_offset)
                
            corrected_time_sec = ts + self._min_clock_offset
            sec = int(corrected_time_sec)
            nanosec = int((corrected_time_sec - sec) * 1e9)
            msg.header.stamp.sec = sec
            msg.header.stamp.nanosec = nanosec
        else:
            msg.header.stamp = now_time.to_msg()
            
        msg.header.frame_id = 'sonar_link'
        
        # Apply downsampling if downsample_scale > 1
        img_polar = frame.img_polar
        theta = info.theta
        dx = info.dx
        dy = info.dy
        nbrange = info.nbrange
        nbvoies = info.nbvoies

        if self.downsample_scale > 1:
            img_polar = img_polar[::self.downsample_scale, ::self.downsample_scale]
            theta = theta[::self.downsample_scale]
            dx = dx * self.downsample_scale
            dy = dy * self.downsample_scale
            nbrange = img_polar.shape[0]
            nbvoies = img_polar.shape[1]
            
        msg.data      = img_polar.flatten().tolist()
        msg.theta     = theta.tolist()
        msg.range_tot = info.range_tot
        msg.offset    = info.offset
        msg.nbrange   = nbrange
        msg.nbvoies   = nbvoies
        msg.theta_ouv = info.theta_ouv
        msg.dx        = dx
        msg.dy        = dy
        self.publisher_.publish(msg)

        # Polar image
        arr = img_polar.copy().astype(np.float32)
        lo, hi = np.percentile(arr, [2, 98])
        norm = np.clip((arr - lo) / (hi - lo + 1e-5) * 255, 0, 255).astype(np.uint8)

        i_msg = Image()
        i_msg.header    = msg.header
        i_msg.height, i_msg.width = norm.shape
        i_msg.encoding  = 'mono8'
        i_msg.is_bigendian = False
        i_msg.step      = i_msg.width
        i_msg.data      = norm.tobytes()
        self.image_pub.publish(i_msg)

        # Fan image
        try:
            if frame.img_fan is not None:
                fan = frame.img_fan.copy().astype(np.float32)
                lo_f, hi_f = np.percentile(fan, [2, 98])
                f_norm = np.clip((fan - lo_f) / (hi_f - lo_f + 1e-5) * 255, 0, 255).astype(np.uint8)

                f_msg = Image()
                f_msg.header    = i_msg.header
                f_msg.height, f_msg.width = f_norm.shape
                f_msg.encoding  = 'mono8'
                f_msg.is_bigendian = False
                f_msg.step      = f_msg.width
                f_msg.data      = f_norm.tobytes()
                self.fan_pub.publish(f_msg)
        except Exception as e:
            self.get_logger().error(f"Fan image error: {e}")

        self.ping_counter += 1


def main(args=None):
    rclpy.init(args=args)
    node = SonarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()