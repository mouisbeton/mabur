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
from mavros_msgs.srv import CommandBool, CommandLong, CommandTOL, SetMode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from std_msgs.msg import String


class MissionNode(Node):

    def __init__(self):
        super().__init__('mission')

        # waypoints_file: a path, or just a file name in this package's config/ folder
        # (e.g. waypoints_V2.yaml). Default: config/waypoints.yaml.
        config_dir = os.path.join(get_package_share_directory('mabur'), 'config')
        wp_file = self.declare_parameter('waypoints_file', 'waypoints.yaml').value
        if os.sep not in wp_file:
            wp_file = os.path.join(config_dir, wp_file)
        self.wp_file = os.path.expanduser(wp_file)
        self.pos_tolerance = self.declare_parameter('pos_tolerance', 0.25).value
        self.yaw_tolerance = self.declare_parameter('yaw_tolerance_deg', 10.0).value
        # Speed (m/s) for legs whose waypoint has no 'speed' of its own, and for the return.
        self.transit_speed = self.declare_parameter('transit_speed', 2.0).value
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
        self.command_client = self.create_client(CommandLong, 'mavros/cmd/command')

        self.current_state = State()
        self.current_pose = None
        self.waypoints = self.load_waypoints(self.wp_file)
        self.current_wp_idx = 0
        self.phase = 'INIT'
        self.mission_status = 'idle'
        self.wp_arrival_time = None
        self.speed_sent_for = None  # waypoint index whose leg speed was last sent

        self.create_timer(0.1, self.control_loop)
        self.get_logger().info(
            f'Mission node ready with {len(self.waypoints)} waypoints from {self.wp_file}.')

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

    def yaw_error_deg(self, yaw_deg: float) -> float:
        if self.current_pose is None:
            return 180.0
        q = self.current_pose.pose.orientation
        yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler('zyx', degrees=True)[0]
        return abs((yaw - yaw_deg + 180.0) % 360.0 - 180.0)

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

    def call_set_speed(self, speed: float):
        # MAV_CMD_DO_CHANGE_SPEED (178): param1 1 = ground speed, param2 m/s, param3 -1 = no
        # throttle change. ArduCopter GUIDED applies it to the position controller.
        if self.command_client.service_is_ready():
            req = CommandLong.Request()
            req.command = 178
            req.param1 = 1.0
            req.param2 = float(speed)
            req.param3 = -1.0
            self.command_client.call_async(req)
            return True
        return False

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
            if self.current_state.armed and self.current_pose.pose.position.z > 0.5:
                # Node (re)started while already flying: a takeoff command would be
                # rejected, so go straight to the climb-to-altitude setpoint.
                self.get_logger().info('Already armed and flying, skipping takeoff.')
                self.phase = 'TAKEOFF'
                return
            self.get_logger().info('Arming motors...', throttle_duration_sec=2.0)
            self.call_arm(True)
            if self.current_state.armed:
                self.phase = 'TAKEOFF'
                self.call_takeoff(self.takeoff_alt)
                self.get_logger().info(f'Taking off to {self.takeoff_alt:.1f} m...')

        elif self.phase == 'TAKEOFF':
            # ArduPilot's takeoff may stop short of takeoff_alt (e.g. when it measures
            # the height with a rangefinder), so once clear of the ground also send
            # the take-off point as a setpoint: it always ends at takeoff_alt.
            z = self.current_pose.pose.position.z
            if z > min(1.0, 0.5 * self.takeoff_alt):
                self.send_setpoint(0.0, 0.0, self.takeoff_alt, 0.0)
            if self.distance_to(0.0, 0.0, self.takeoff_alt) <= self.pos_tolerance:
                self.get_logger().info('Takeoff complete. Starting waypoint scan...')
                self.phase = 'WAYPOINTS'
                self.mission_status = 'scanning'

        elif self.phase == 'WAYPOINTS':
            wp = self.waypoints[self.current_wp_idx]
            tx, ty, tz, tyaw = wp['x'], wp['y'], wp['z'], wp['yaw']
            if self.speed_sent_for != self.current_wp_idx:
                # Speed for the leg TO this waypoint: its own 'speed', else transit_speed.
                speed = float(wp.get('speed', self.transit_speed))
                if self.call_set_speed(speed):
                    self.speed_sent_for = self.current_wp_idx
                    self.get_logger().info(
                        f"Leg to WP {self.current_wp_idx + 1} ({wp.get('name', '')}) "
                        f'at {speed:.1f} m/s')
            self.send_setpoint(tx, ty, tz, tyaw)

            # Reached = in position AND facing the right way, so a turn finishes before
            # the next leg starts (the camera must face the rack when a scan pass begins).
            if (self.distance_to(tx, ty, tz) <= self.pos_tolerance
                    and self.yaw_error_deg(tyaw) <= self.yaw_tolerance):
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
                        self.call_set_speed(self.transit_speed)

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
