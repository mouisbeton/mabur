"""Start Gazebo with the warehouse, the Gazebo-ROS bridge and MAVROS."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# Gazebo -> ROS only ('[')
BRIDGED_TOPICS = [
    '/oakd/left/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    '/oakd/right/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    '/oakd/rgb/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
    '/oakd/rgb/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
    '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
]


def generate_launch_description():
    """Return the launch description."""
    gui = LaunchConfiguration('gui')
    world = LaunchConfiguration('world')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false'],
                              description='false: no Gazebo window, uses less CPU/GPU'),
        DeclareLaunchArgument('world', default_value='warehouse.sdf',
                              description='World file, found through GZ_SIM_RESOURCE_PATH'),
        DeclareLaunchArgument('fcu_url', default_value='udp://:14550@',
                              description='Where MAVROS listens for ArduPilot'),

        ExecuteProcess(cmd=['gz', 'sim', '-r', world], output='screen',
                       condition=IfCondition(gui)),
        # Without a window the cameras still have to be rendered
        ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', world],
                       output='screen', condition=UnlessCondition(gui)),

        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             arguments=BRIDGED_TOPICS),

        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('mavros'), 'launch', 'apm.launch'])),
            # This MAVROS has no namespace by default, our nodes use /mavros/...
            launch_arguments={'fcu_url': LaunchConfiguration('fcu_url'),
                              'namespace': 'mavros'}.items()),
    ])
