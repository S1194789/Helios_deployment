import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    sdk_path = os.path.abspath(os.path.join(launch_dir, '..', 'blueview_ros', 'sdk', 'libbvtsdk.so.3.5.0'))

    return LaunchDescription([
        # # 1. GNSS node (Bin3 -> GnssInfo)
        Node(
            package='blueview_ros',
            executable='gnss_node',
            name='gnss_node',
            output='screen'
        ),
        
        # # 2. sonar node (Live SDK -> SonarInfo)
        Node(
            package='blueview_ros',
            executable='sonar_node',
            name='sonar_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'ip': '10.43.20.29',
                'lib_path': sdk_path,
                'frequency': 2250,
                'range_start': 0.248,
                'range_stop': 10.0
            }]
        ),
        
        # 3. processing node
        Node(
            package='blueview_ros',
            executable='processing_node',
            name='processing_node',
            output='screen',
            sigterm_timeout='1800.0',
            sigkill_timeout='1800.0'
        ),

        # 4. visualization node
        Node(
            package='blueview_ros',
            executable='visualization_node',
            name='visualization_node',
            output='screen'
        ),
    ])
