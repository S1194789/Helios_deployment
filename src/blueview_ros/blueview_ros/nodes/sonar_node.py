#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from blueview_msg.msg import SonarInfo
from sensor_msgs.msg import Image
import numpy as np
from pathlib import Path
from blueview_ros.core.config import cfg_data  
from blueview_ros.drivers.live_sonar import LiveSonarSource

import blueview_ros.sdk as _sdk_pkg
_DEFAULT_LIB_PATH = str(Path(_sdk_pkg.__file__).resolve().parent / 'libbvtsdk.so.3.5.0')

class SonarNode(Node):
    def __init__(self):
        super().__init__('blueview_sonar_node')

        # ── 1. parameters declaration ──────────────────────────────
        self.declare_parameters(
            namespace='',
            parameters=[
                ('ip',          '10.43.20.29'),
                ('lib_path',    _DEFAULT_LIB_PATH),
                ('publish_rate', 2.0),
                ('frequency',    2250), # 기본값 설정
                ('range_start',  0.5),
                ('range_stop',   7.0),
            ]
        )

        self.ip       = self.get_parameter('ip').value
        self.lib_path = self.get_parameter('lib_path').value
        self.ping_counter = 0

        # ── 1. connect ──────────────────────────────────────────────
        self.source = LiveSonarSource(self.ip, self.lib_path,cfg=cfg_data)
        if not self.source.connect():
            self.get_logger().error("[sonarlive] failed to connect")
            return

        # ── 2. head selection (Automatic from parameters) ────────────────
        available = list(self.source.head_dic.keys())
        self.get_logger().info(f"[sonarlive] {len(available)} head(s) found: {available} kHz")

        # get value from launch file or default parameter
        freq = self.get_parameter('frequency').value
        if freq not in available:
            self.get_logger().warn(f"[sonarlive] param freq {freq} not in {available}. Using {available[0]}")
            freq = available[0]

        if not self.source.select_head(freq):
            self.get_logger().error(f"[sonarlive] select_head({freq}) failed")
            return

        # ── 3. range (Automatic from parameters) ─────────────────────
        r_start = self.get_parameter('range_start').value
        r_stop  = self.get_parameter('range_stop').value
        self.source.set_range(r_start, r_stop)

        self.get_logger().info(
            f"[sonarlive] ready — head={freq}kHz  range={r_start}~{r_stop}m"
        )
        self.add_on_set_parameters_callback(self.parameter_callback)

        # ── 5. Publisher / timer ────────────────────────────────
        self.publisher_ = self.create_publisher(SonarInfo, 'sonar/info',      10)
        self.image_pub  = self.create_publisher(Image,     'sonar/image_raw', 10)
        self.fan_pub    = self.create_publisher(Image,     'sonar/image_fan', 10)

        period = 1.0 / self.get_parameter('publish_rate').value
        self.timer = self.create_timer(period, self.timer_callback)
        self.get_logger().info('[sonarlive] successfully started')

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
        for param in params:
            if param.name == 'frequency':
                self.source.select_head(param.value)

            elif param.name in ('range_start', 'range_stop'):
                start = self.get_parameter('range_start').value
                stop  = self.get_parameter('range_stop').value
                if param.name == 'range_start': start = param.value
                else:                            stop  = param.value
                self.source.set_range(start, stop)

        return rclpy.node.SetParametersResult(successful=True)

    # ── timer callback ──────────────────────────────────────────────

    def timer_callback(self):
        frame, info, ts = self.source.get_ping(self.ping_counter)
        if frame is None or info is None:
            return

        # SonarInfo
        msg = SonarInfo()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'sonar_link'
        msg.data      = frame.img_polar.flatten().tolist()
        msg.theta     = info.theta.tolist()
        msg.range_tot = info.range_tot
        msg.offset    = info.offset
        msg.nbrange   = info.nbrange
        msg.nbvoies   = info.nbvoies
        msg.theta_ouv = info.theta_ouv
        msg.dx        = info.dx
        msg.dy        = info.dy
        self.publisher_.publish(msg)

        # Polar image
        arr = frame.img_polar.copy().astype(np.float32)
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