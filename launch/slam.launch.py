"""Start ORB-SLAM3 stereo and slam_to_mavros. The drone must be on the pad."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, NotSubstitution, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Return the launch description."""
    return LaunchDescription([
        DeclareLaunchArgument('gps', default_value='false', choices=['true', 'false'],
                              description='false: send the SLAM pose to ArduPilot. '
                                          'Use the same value for sitl.launch.py'),
        DeclareLaunchArgument('vocabulary',
                              default_value=os.path.expanduser(
                                  '~/ORB_SLAM3/Vocabulary/ORBvoc.txt')),
        DeclareLaunchArgument('camera_config',
                              default_value=PathJoinSubstitution(
                                  [FindPackageShare('mabur'), 'config',
                                   'orbslam3_stereo.yaml'])),

        Node(package='orbslam3', executable='stereo', output='screen',
             arguments=[LaunchConfiguration('vocabulary'),
                        LaunchConfiguration('camera_config'),
                        'false'],   # the images are already rectified
             remappings=[('camera/left', '/oakd/left/image_raw'),
                         ('camera/right', '/oakd/right/image_raw')]),

        Node(package='mabur', executable='slam_to_mavros', output='screen',
             parameters=[{'send_to_mavros': ParameterValue(
                 NotSubstitution(LaunchConfiguration('gps')), value_type=bool)}]),
    ])
