"""Start the 2D grid and RViz."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Return the launch description."""
    rviz_config = PathJoinSubstitution(
        [FindPackageShare('mabur'), 'config', 'mabur.rviz'])
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false'],
                              description='false: only the grid, no RViz window'),

        Node(package='mabur', executable='grid_map', output='screen'),
        Node(package='rviz2', executable='rviz2', output='screen',
             arguments=['-d', rviz_config],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
