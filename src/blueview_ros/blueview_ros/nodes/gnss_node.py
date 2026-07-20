import rclpy
from rclpy.node import Node
# import messages from binary3(not sure)
from hemisphere_v500.msg import Binary3
from blueview_msg.msg import GnssInfo

class GnssNode(Node):
    def __init__(self):
        super().__init__('gnss_node')
        
        # ----- 1. subscribe (/bin3) -----
        self.subscription_bin3 = self.create_subscription(
            Binary3,
            '/bin3',
            self.bin3_callback,
            10)
            
        # ----- 2. publish gnss info -----
        self.gnss_pub = self.create_publisher(GnssInfo, 'gnss/info', 10)
        self.get_logger().info('GNSS Bridge Node (Binary3 -> GnssInfo) Started')

    def bin3_callback(self, msg):
        # new message
        g_msg = GnssInfo()
        
        # timestamp: Always use local PC clock to ensure perfect synchronization with sonar_node
        g_msg.header.stamp = self.get_clock().now().to_msg()
        g_msg.header.frame_id = "gnss_link"

        
        # copy raw data
        g_msg.latitude = msg.latitude
        g_msg.longitude = msg.longitude
        
        
        # heading correction --> publish yaw
        cap = msg.heading - 90.0
        if cap > 180.0:
            cap -= 360.0
        elif cap < -180.0:
            cap += 360.0
        
        g_msg.yaw = float(cap)
        
        # velocity (fill with 0.0 as default)
        g_msg.vn = 0.0
        g_msg.ve = 0.0
        g_msg.vd = 0.0 # TODO: Need to implement velocity down component
        
        # ----- 3. publish -----
        self.gnss_pub.publish(g_msg)

def main(args=None):
    rclpy.init(args=args)
    node = GnssNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()
