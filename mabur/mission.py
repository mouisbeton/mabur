"""Autonomous warehouse waypoint mission node for ArduPilot via MAVROS.

Executes: GUIDED -> arm -> takeoff -> fly waypoints (two heights) -> return -> land.
Publishes progress on /mabur/mission_state ('idle', 'scanning', 'done').
"""

import os
import time

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import String


class MissionNode(Node):

    def __init__(self):
        super().__init__('mission')

        default_wp_file = os.path.join(
            get_package_share_directory('mabur'), 'config', 'waypoints.yaml'
        )
        self.wp_file = self.declare_parameter('waypoints_file', default_wp_file).value
        self.pos_tolerance = self.declare_parameter('pos_tolerance', 0.25).value
        self.hover_hold_sec = self.declare_parameter('hover_hold_sec', 2.0).value
        self.takeoff_alt = self.declare_parameter('takeoff_alt', 1.8).value
        self.map_frame = self.declare_parameter('map_frame', 'map').value

        mavros_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(State, 'mavros/state', self.on_state, 10)
        self.create_subscription(
            PoseStamped, 'mavros/local_position/pose', self.on_pose, mavros_qos
        )

        self.setpoint_pub = self.create_publisher(
            PoseStamped, 'mavros/setpoint_position/local', 10
        )
        self.mission_state_pub = self.create_publisher(String, 'mabur/mission_state', 10)

        self.arming_client = self.create_client(CommandBool, 'mavros/cmd/arming')
        self.set_mode_client = self.create_client(SetMode, 'mavros/set_mode')
        self.takeoff_client = self.create_client(CommandTOL, 'mavros/cmd/takeoff')
        self.land_client = self.create_client(CommandTOL, 'mavros/cmd/land')

        self.current_state = State()
        self.current_pose = None
        self.waypoints = self.load_waypoints(self.wp_file)
        self.current_wp_idx = 0
        self.phase = 'INIT'
        self.mission_status = 'idle'
        self.wp_arrival_time = None

        self.create_timer(0.1, self.control_loop)
        self.get_logger().info(f'Mission node ready with {len(self.waypoints)} waypoints.')

    def load_waypoints(self, path: str):
        try:
            with open(path, 'r') as f:
                data = yaml.safe_load(f) or {}
                return data.get('waypoints', [])
        except Exception as e:
            self.get_logger().error(f'Failed to load {path}: {e}')
            return []

    def on_state(self, msg: State):
        self.current_state = msg

    def on_pose(self, msg: PoseStamped):
        self.current_pose = msg

    def publish_mission_state(self, status: str):
        self.mission_status = status
        msg = String()
        msg.data = status
        self.mission_state_pub.publish(msg)

    def send_setpoint(self, x: float, y: float, z: float, yaw_deg: float):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.map_frame
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)

        qx, qy, qz, qw = Rotation.from_euler('z', yaw_deg, degrees=True).as_quat()
        pose.pose.orientation.x = float(qx)
        pose.pose.orientation.y = float(qy)
        pose.pose.orientation.z = float(qz)
        pose.pose.orientation.w = float(qw)
        self.setpoint_pub.publish(pose)

    def distance_to(self, x: float, y: float, z: float) -> float:
        if self.current_pose is None:
            return float('inf')
        p = self.current_pose.pose.position
        return float(np.linalg.norm([p.x - x, p.y - y, p.z - z]))

    def call_set_mode(self, mode: str):
        if self.set_mode_client.service_is_ready():
            req = SetMode.Request()
            req.custom_mode = mode
            self.set_mode_client.call_async(req)

    def call_arm(self, arm: bool):
        if self.arming_client.service_is_ready():
            req = CommandBool.Request()
            req.value = arm
            self.arming_client.call_async(req)

    def call_takeoff(self, altitude: float):
        if self.takeoff_client.service_is_ready():
            req = CommandTOL.Request()
            req.altitude = float(altitude)
            self.takeoff_client.call_async(req)

    def call_land(self):
        if self.land_client.service_is_ready():
            self.land_client.call_async(CommandTOL.Request())

    def control_loop(self):
        self.publish_mission_state(self.mission_status)

        if not self.current_state.connected or self.current_pose is None:
            return

        if not self.waypoints:
            self.get_logger().warn('No waypoints loaded.', throttle_duration_sec=5.0)
            return

        if self.phase == 'INIT':
            self.get_logger().info('Requesting GUIDED mode...', throttle_duration_sec=2.0)
            self.call_set_mode('GUIDED')
            if self.current_state.mode == 'GUIDED':
                self.phase = 'ARM'

        elif self.phase == 'ARM':
            self.get_logger().info('Arming motors...', throttle_duration_sec=2.0)
            self.call_arm(True)
            if self.current_state.armed:
                self.phase = 'TAKEOFF'
                self.call_takeoff(self.takeoff_alt)
                self.get_logger().info(f'Taking off to {self.takeoff_alt:.1f} m...')

        elif self.phase == 'TAKEOFF':
            if self.current_pose.pose.position.z >= (self.takeoff_alt - 0.2):
                self.get_logger().info('Takeoff complete. Starting waypoint scan...')
                self.phase = 'WAYPOINTS'
                self.mission_status = 'scanning'

        elif self.phase == 'WAYPOINTS':
            wp = self.waypoints[self.current_wp_idx]
            tx, ty, tz, tyaw = wp['x'], wp['y'], wp['z'], wp['yaw']
            self.send_setpoint(tx, ty, tz, tyaw)

            if self.distance_to(tx, ty, tz) <= self.pos_tolerance:
                if self.wp_arrival_time is None:
                    self.wp_arrival_time = time.monotonic()
                    name = wp.get('name', '')
                    self.get_logger().info(
                        f'Reached WP {self.current_wp_idx + 1}/{len(self.waypoints)}: {name}'
                    )
                elif (time.monotonic() - self.wp_arrival_time) >= self.hover_hold_sec:
                    self.wp_arrival_time = None
                    self.current_wp_idx += 1
                    if self.current_wp_idx >= len(self.waypoints):
                        self.get_logger().info('All waypoints complete. Returning to pad...')
                        self.phase = 'RETURN'

        elif self.phase == 'RETURN':
            self.send_setpoint(0.0, 0.0, self.takeoff_alt, 0.0)
            if self.distance_to(0.0, 0.0, self.takeoff_alt) <= self.pos_tolerance:
                self.get_logger().info('Above pad. Landing...')
                self.call_land()
                self.phase = 'LAND'

        elif self.phase == 'LAND':
            if not self.current_state.armed or self.current_pose.pose.position.z <= 0.15:
                self.get_logger().info('Landed. Mission done.')
                self.mission_status = 'done'
                self.phase = 'DONE'


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
