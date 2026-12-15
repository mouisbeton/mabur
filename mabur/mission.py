"""Fly the warehouse inventory mission with MAVROS and ArduPilot GUIDED mode.

The mission runs on GPS (or any source feeding ArduPilot's local position):
GUIDED -> arm -> take-off -> scan waypoints -> return to the pad -> LAND.

Waypoints are loaded from ``waypoints.yaml`` and are relative to the drone's
position at take-off (+x forward, +y left, +z up; yaw 0 faces +x, pi/2 faces
+y).  The route is stored in the package's ``config`` directory by default.

Topics and services used:
  subscribes  /mavros/state                    mavros_msgs/State
              /mavros/local_position/pose     geometry_msgs/PoseStamped
              /mavros/extended_state          mavros_msgs/ExtendedState
  publishes   /mavros/setpoint_position/local  geometry_msgs/PoseStamped
              /mabur/mission_state            std_msgs/String  ("scanning", "done")
  calls       /mavros/cmd/arming               mavros_msgs/CommandBool
              /mavros/set_mode                 mavros_msgs/SetMode
"""

import math
import os
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import ExtendedState, State
from mavros_msgs.srv import CommandBool, SetMode
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def load_waypoints(path):
    """Read and validate a mission waypoints YAML file."""
    with open(path, encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or not isinstance(data.get('waypoints'), list):
        raise ValueError(f'{path}: expected a mapping with a "waypoints" list')
    if not data['waypoints']:
        raise ValueError(f'{path}: "waypoints" is empty')
    for index, waypoint in enumerate(data['waypoints']):
        position = waypoint.get('position')
        if (not isinstance(position, (list, tuple)) or len(position) != 3
                or not all(isinstance(value, (int, float)) for value in position)):
            raise ValueError(f'waypoint {index}: position must be [x, y, z]')
        if not isinstance(waypoint.get('yaw', 0.0), (int, float)):
            raise ValueError(f'waypoint {index}: yaw must be a number (radians)')
        if not isinstance(waypoint.get('scan', False), bool):
            raise ValueError(f'waypoint {index}: scan must be true or false')
        if not isinstance(waypoint.get('dwell', 0.822)), (int, float)):
            raise ValueError(f'waypoint {index}: dwell must be a number (seconds)')
    return data


def yaw_from_quaternion(q):
    """Extract yaw (radians, ENU, 0 = +x) from a geometry_msgs quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi)."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_from_yaw(yaw):
    """Return (x, y, z, w) for a rotation around z (ENU yaw)."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def distance_3d(a, b):
    """Euclidean distance between two (x, y, z) tuples."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class Mission(Node):

    def __init__(self):
        super().__init__('mission')

        waypoints_file = self.declare_parameter('waypoints_file', '').value
        if not waypoints_file:
            waypoints_file = os.path.join(
                get_package_share_directory('mabur'), 'config', 'waypoints.yaml')
        self.waypoints_file = waypoints_file
        profile = load_waypoints(waypoints_file)

        self.takeoff_altitude = float(profile.get('takeoff_altitude', 1.8))
        self.return_altitude = float(profile.get('return_altitude', self.takeoff_altitude))
        self.position_tolerance = float(profile.get('position_tolerance', 0.35))
        self.yaw_tolerance = float(profile.get('yaw_tolerance', 0.25))
        self.default_dwell = float(profile.get('dwell', 1.5))
        self.waypoint_timeout = float(profile.get('waypoint_timeout', 45.0))
        self.takeoff_timeout = float(profile.get('takeoff_timeout', 30.0))
        self.return_timeout = float(profile.get('return_timeout', 45.0))
        self.land_timeout = float(profile.get('land_timeout', 90.0))
        self.setpoint_rate = float(self.declare_parameter('setpoint_rate', 20.0).value)
        self.startup_delay = float(self.declare_parameter('startup_delay', 1.0).value)

        self.waypoints = profile['waypoints']
        self.get_logger().info(
            f'Loaded {len(self.waypoints)} waypoints from {waypoints_file}')

        self.state = None
        self.local_pose = None
        self.extended_state = None

        # Connection / state subscriptions
        self.create_subscription(State, 'mavros/state', self.on_state, 10)
        self.create_subscription(
            PoseStamped, 'mavros/local_position/pose', self.on_local_pose, 10)
        self.create_subscription(
            ExtendedState, 'mavros/extended_state', self.on_extended_state, 10)

        # Position setpoints (ENU, frame "map"; MAVROS converts to NED)
        self.setpoint_pub = self.create_publisher(
            PoseStamped, 'mavros/setpoint_position/local', 10)

        # Progress for the counting node: "scanning" then "done"
        state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.mission_state_pub = self.create_publisher(
            String, 'mabur/mission_state', state_qos)
        self.mission_state = None

        # MAVROS command services
        self.arm_client = self.create_client(CommandBool, 'mavros/cmd/arming')
        self.mode_client = self.create_client(SetMode, 'mavros/set_mode')

        # Async service call bookkeeping
        self.arm_future = None
        self.mode_future = None
        self.arm_request_time = 0.0
        self.mode_request_time = 0.0
        self.arm_cooldown_until = 0.0
        self.mode_cooldown_until = 0.0
        self.last_warn_time = 0.0
        self.service_retry_interval = 1.0
        self.service_timeout = 2.0

        # Mission state machine
        self.phase = 'wait_ready'
        self.phase_start = time.monotonic()
        self.ready_since = None
        self.origin = None
        self.initial_yaw = 0.0
        self.target = None
        self.waypoint_index = 0
        self.waypoint_reached_time = None
        self.last_status_time = 0.0

        self.create_timer(1.0 / self.setpoint_rate, self.tick)
        self.create_timer(1.0, self.status_timer)
        self.get_logger().info(
            'Waiting for MAVROS: /mavros/state connected and /mavros/local_position/pose')

    # Callbacks

    def on_state(self, msg):
        self.state = msg

    def on_local_pose(self, msg):
        self.local_pose = msg

    def on_extended_state(self, msg):
        self.extended_state = msg

    # Helpers

    def set_mission_state(self, value):
        if value == self.mission_state:
            return
        self.mission_state = value
        self.publish_mission_state()

    def publish_mission_state(self):
        if self.mission_state is not None:
            self.mission_state_pub.publish(String(data=self.mission_state))

    def status_timer(self):
        now = time.monotonic()
        self.publish_mission_state()
        self.last_status_time = now

    def current_position(self):
        position = self.local_pose.pose.position
        return (position.x, position.y, position.z)

    def current_yaw(self):
        return yaw_from_quaternion(self.local_pose.pose.orientation)

    def publish_setpoint(self):
        if self.target is None:
            return
        x, y, z, yaw = self.target
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = float(z)
        qx, qy, qz, qw = quaternion_from_yaw(yaw)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.setpoint_pub.publish(pose)

    def target_waypoint(self, index):
        waypoint = self.waypoints[index]
        px, py, pz = waypoint['position']
        # Coordinates are relative to the pad; anchors captured at take-off.
        return (self.origin[0] + float(px),
                self.origin[1] + float(py),
                self.origin[2] + float(pz),
                float(waypoint.get('yaw', 0.0)))

    def is_reached(self, target, check_yaw=True):
        if self.local_pose is None:
            return False
        if distance_3d(self.current_position(), target[:3]) > self.position_tolerance:
            return False
        if check_yaw:
            error = abs(wrap_angle(self.current_yaw() - target[3]))
            if error > self.yaw_tolerance:
                return False
        return True

    def warn_throttled(self, text):
        now = time.monotonic()
        if now - self.last_warn_time >= 3.0:
            self.last_warn_time = now
            self.get_logger().warn(text)

    # Async service calls

    def call_arming(self, value, now):
        if self.arm_future is not None:
            if self.arm_future.done():
                future, self.arm_future = self.arm_future, None
                self.arm_cooldown_until = now + self.service_retry_interval
                try:
                    result = future.result()
                    if result.success:
                        self.get_logger().info(f'Arm request accepted (value={value})')
                    else:
                        self.warn_throttled(
                            f'Arm request rejected (value={value}, result={result.result})')
                except Exception as exc:  # noqa: BLE001 - service error should be logged
                    self.warn_throttled(f'Arm service error: {exc}')
            elif now - self.arm_request_time > self.service_timeout:
                self.arm_future.cancel()
                self.arm_future = None
                self.arm_cooldown_until = now + self.service_retry_interval
            return
        if now < self.arm_cooldown_until:
            return
        if not self.arm_client.service_is_ready():
            self.warn_throttled('Waiting for /mavros/cmd/arming service')
            return
        request = CommandBool.Request()
        request.value = bool(value)
        self.arm_request_time = now
        self.arm_cooldown_until = now
        self.arm_future = self.arm_client.call_async(request)

    def call_set_mode(self, mode, now):
        if self.mode_future is not None:
            if self.mode_future.done():
                future, self.mode_future = self.mode_future, None
                self.mode_cooldown_until = now + self.service_retry_interval
                try:
                    result = future.result()
                    if result.mode_sent:
                        self.get_logger().info(f'Mode request accepted: {mode}')
                    else:
                        self.warn_throttled(f'Mode request rejected: {mode}')
                except Exception as exc:  # noqa: BLE001 - service error should be logged
                    self.warn_throttled(f'Set mode service error: {exc}')
            elif now - self.mode_request_time > self.service_timeout:
                self.mode_future.cancel()
                self.mode_future = None
                self.mode_cooldown_until = now + self.service_retry_interval
            return
        if now < self.mode_cooldown_until:
            return
        if not self.mode_client.service_is_ready():
            self.warn_throttled('Waiting for /mavros/set_mode service')
            return
        request = SetMode.Request()
        request.base_mode = 0
        request.custom_mode = mode
        self.mode_request_time = now
        self.mode_cooldown_until = now
        self.mode_future = self.mode_client.call_async(request)

    # Mission state machine

    def enter_phase(self, phase, now):
        self.phase = phase
        self.phase_start = now
        self.get_logger().info(f'Mission phase: {phase}')

    def fail(self, reason):
        self.get_logger().error(f'Mission failed: {reason}')
        self.set_mission_state('failed')
        self.phase = 'failed'

    def tick(self):
        now = time.monotonic()
        if self.phase in ('done', 'failed'):
            return

        if self.phase == 'wait_ready':
            if not (self.state and self.state.connected and self.local_pose is not None):
                return
            if self.ready_since is None:
                self.ready_since = now
                x, y, z = self.current_position()
                self.origin = (x, y, z)
                self.initial_yaw = self.current_yaw()
                self.target = (x, y, z, self.initial_yaw)
                self.get_logger().info(
                    'MAVROS connected; origin at '
                    f'({x:.2f}, {y:.2f}, {z:.2f}) m, yaw={self.initial_yaw:.2f} rad')
            self.publish_setpoint()
            if now - self.ready_since < self.startup_delay:
                return
            # Capture the resting pose right before take-off.
            x, y, z = self.current_position()
            self.origin = (x, y, z)
            self.initial_yaw = self.current_yaw()
            self.target = (x, y, z, self.initial_yaw)
            self.ready_since = None
            self.enter_phase('guided', now)
            return

        if self.state is None:
            self.warn_throttled('No /mavros/state received')
            return

        if self.phase == 'guided':
            self.publish_setpoint()
            if self.state.mode == 'GUIDED':
                self.enter_phase('arm', now)
                return
            self.call_set_mode('GUIDED', now)
            if now - self.phase_start > 15.0:
                self.fail('timed out switching to GUIDED mode')
            return

        if self.phase == 'arm':
            self.publish_setpoint()
            if self.state.armed:
                self.target = (self.origin[0], self.origin[1],
                               self.origin[2] + self.takeoff_altitude,
                               self.initial_yaw)
                self.get_logger().info(
                    f'Armed; taking off to {self.takeoff_altitude:.2f} m above pad')
                self.enter_phase('takeoff', now)
                return
            self.call_arming(True, now)
            if now - self.phase_start > 20.0:
                self.fail('timed out waiting for arming')
            return

        if self.phase == 'takeoff':
            self.publish_setpoint()
            if self.is_reached(self.target, check_yaw=False):
                self.waypoint_index = 0
                self.waypoint_reached_time = None
                self.target = self.target_waypoint(0)
                self.enter_phase('waypoints', now)
                self.set_mission_state('scanning')
                waypoint = self.waypoints[0]
                self.get_logger().info(
                    f'Scanning started; waypoint 1/{len(self.waypoints)}: '
                    f'{waypoint.get("name", "")}')
                return
            if now - self.phase_start > self.takeoff_timeout:
                self.fail('timed out during take-off')
            return

        if self.phase == 'waypoints':
            self.publish_setpoint()
            waypoint = self.waypoints[self.waypoint_index]
            target = self.target
            if self.is_reached(target, check_yaw=True):
                if self.waypoint_reached_time is None:
                    self.waypoint_reached_time = now
                    self.get_logger().info(
                        f'Reached waypoint {self.waypoint_index + 1}/'
                        f'{len(self.waypoints)}: {waypoint.get("name", "")}')
                dwell = float(waypoint.get(
                    'dwell', self.default_dwell if waypoint.get('scan', False) else 0.0))
                if now - self.waypoint_reached_time >= dwell:
                    self.waypoint_index += 1
                    self.waypoint_reached_time = None
                    if self.waypoint_index >= len(self.waypoints):
                        self.target = (self.origin[0], self.origin[1],
                                       self.origin[2] + self.return_altitude, 0.0)
                        self.enter_phase('return', now)
                        self.get_logger().info(
                            'All waypoints done; returning to the pad and landing')
                    else:
                        self.target = self.target_waypoint(self.waypoint_index)
                        self.phase_start = now
                        next_wp = self.waypoints[self.waypoint_index]
                        self.get_logger().info(
                            f'Flying to waypoint {self.waypoint_index + 1}/'
                            f'{len(self.waypoints)}: {next_wp.get("name", "")}')
                return
            # If we drift out of tolerance while dwelling, wait until stable again.
            self.waypoint_reached_time = None
            if now - self.phase_start > self.waypoint_timeout:
                self.fail(f'timed out going to waypoint {self.waypoint_index + 1} '
                          f'({waypoint.get("name", "")})')
            return

        if self.phase == 'return':
            self.publish_setpoint()
            if self.is_reached(self.target, check_yaw=False):
                self.get_logger().info(
                    f'Back at pad at {self.return_altitude:.2f} m; switching to LAND')
                self.enter_phase('land', now)
                return
            if now - self.phase_start > self.return_timeout:
                self.fail('timed out returning to the pad')
            return

        if self.phase == 'land':
            if self.state.mode == 'LAND':
                # LAND mode handles the descent; stop streaming GUIDED targets.
                landed_ext = (
                    self.extended_state is not None
                    and self.extended_state.landed_state
                    == ExtendedState.LANDED_STATE_ON_GROUND)
                near_ground = (
                    self.local_pose is not None
                    and abs(self.current_position()[2] - self.origin[2])
                    <= max(self.position_tolerance, 0.3))
                if near_ground and (landed_ext or not self.state.armed):
                    self.set_mission_state('done')
                    self.enter_phase('done', now)
                    self.get_logger().info(
                        'Mission done: landed on the pad. Ctrl-C to exit.')
                    return
                if now - self.phase_start > self.land_timeout:
                    self.fail('timed out waiting for landing')
                return
            self.publish_setpoint()
            self.call_set_mode('LAND', now)
            if now - self.phase_start > 15.0:
                self.fail('timed out switching to LAND mode')
            return


def main(args=None):
    rclpy.init(args=args)
    node = Mission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
