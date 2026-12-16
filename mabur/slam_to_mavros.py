"""Turn ORB-SLAM3's left-camera pose into the drone's pose.

ORB-SLAM3 publishes the pose of the left camera in its own frame ``orb_map``: the left
camera's optical frame (x right, y down, z forward) at the first tracked image.

This node converts it into the pose of the drone body ``base_link`` (x forward, y left,
z up) in a frame ``map`` whose origin is the drone body at that first image, i.e. the
take-off spot and heading. It also publishes the TF frames RViz needs.

    camera pose (orb_map)  ->  body pose (map)
    T_map_base = M * T_orb_cam * M^-1,   M = pose of the left camera in base_link

Subscribes:  /orb_slam3/camera_pose      geometry_msgs/PoseStamped
             /orb_slam3/tracking_state   std_msgs/String
Publishes:   /mabur/slam_pose            geometry_msgs/PoseStamped  (frame map)
             /mabur/slam_path            nav_msgs/Path              (frame map)
             TF  map -> base_link        (every pose)
             TF  map -> orb_map, base_link -> oakd_*_optical_frame  (static)

With send_to_mavros:=true (GPS-free flight, sim/config/iris_oakd_nogps.parm) it also
feeds ArduPilot through MAVROS:
  /mavros/vision_pose/pose                the body pose, as the EKF's position and heading
  /mavros/global_position/set_gp_origin   the EKF origin (a made-up lat/lon), until set
and guards it: a pose that jumps further than the drone can fly is never sent (ORB-SLAM3
relocalised or started a new map), and from then on nothing is sent. If the drone is
armed and no good pose has been sent for lost_timeout seconds, it switches to LAND.
"""

import signal
import time

import numpy as np
import rclpy
from geographic_msgs.msg import GeoPointStamped
from geometry_msgs.msg import PoseStamped, TransformStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import SetMode
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

# Optical camera axes (x right, y down, z forward) written in body axes
# (x forward, y left, z up): columns are the optical x, y, z axes.
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0],
                           [-1.0, 0.0, 0.0],
                           [0.0, -1.0, 0.0]])


def make_transform(R, t):
    """Rotation + translation -> 4x4 homogeneous transform."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def pose_to_matrix(pose):
    p, q = pose.position, pose.orientation
    return make_transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])


def fill_pose(pose, T):
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in T[:3, 3])
    pose.orientation.x, pose.orientation.y = float(x), float(y)
    pose.orientation.z, pose.orientation.w = float(z), float(w)


def camera_pose_to_body_pose(T_orb_cam, T_base_cam):
    """Left-camera pose in orb_map -> body pose in map."""
    return T_base_cam @ T_orb_cam @ np.linalg.inv(T_base_cam)


class SlamToMavros(Node):

    def __init__(self):
        super().__init__('slam_to_mavros')

        # OAK-D Lite mount: centre of the camera in base_link (m), and the stereo baseline.
        oakd_position = np.array(self.declare_parameter('oakd_position', [0.11, 0.0, -0.02]).value)
        baseline = self.declare_parameter('stereo_baseline', 0.075).value
        self.map_frame = self.declare_parameter('map_frame', 'map').value
        self.base_frame = self.declare_parameter('base_frame', 'base_link').value
        self.orb_frame = self.declare_parameter('orb_frame', 'orb_map').value
        # Add a point to the path only after moving this far (m), to keep it small.
        self.path_step = self.declare_parameter('path_min_step', 0.05).value
        # Feed the body pose to ArduPilot in place of GPS (see the module docstring).
        self.send_to_mavros = self.declare_parameter('send_to_mavros', False).value

        # Left camera (ORB-SLAM's reference camera) is half a baseline to the left.
        left = oakd_position + [0.0, baseline / 2, 0.0]
        right = oakd_position - [0.0, baseline / 2, 0.0]
        self.T_base_left = make_transform(R_BODY_OPTICAL, left)

        self.pose_pub = self.create_publisher(PoseStamped, 'mabur/slam_pose', 10)
        self.path_pub = self.create_publisher(Path, 'mabur/slam_path', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_broadcaster = StaticTransformBroadcaster(self)

        self.path = Path()
        self.path.header.frame_id = self.map_frame
        self.last_path_position = None

        # Fixed frames. orb_map is where the left camera was when the body was at the map
        # origin, so map -> orb_map is the same as base_link -> left camera.
        self.static_broadcaster.sendTransform([
            self.make_tf(self.map_frame, self.orb_frame, self.T_base_left),
            self.make_tf(self.base_frame, 'oakd_left_optical_frame', self.T_base_left),
            self.make_tf(self.base_frame, 'oakd_right_optical_frame',
                         make_transform(R_BODY_OPTICAL, right)),
            self.make_tf(self.base_frame, 'oakd_rgb_optical_frame',
                         make_transform(R_BODY_OPTICAL, oakd_position)),
        ])

        # Connection status: log only when it changes.
        self.pose_timeout = self.declare_parameter('pose_timeout', 2.0).value   # s, wall time
        self.last_pose_time = None
        self.receiving = False
        self.tracking_state = None

        self.create_subscription(PoseStamped, 'orb_slam3/camera_pose', self.on_camera_pose, 10)
        self.create_subscription(String, 'orb_slam3/tracking_state', self.on_tracking_state, 10)
        self.create_timer(1.0, self.check_connection)
        if self.send_to_mavros:
            self.setup_mavros()
        self.get_logger().info(
            f'Waiting for /orb_slam3/camera_pose (send_to_mavros={self.send_to_mavros})')

    # ---- Feeding ArduPilot (send_to_mavros) ----------------------------------------------

    def setup_mavros(self):
        # EKF origin: without GPS the EKF needs a lat/lon/alt to call (0, 0, 0). Any point
        # works; the default is SITL's default home, so the MAVProxy map looks the same.
        self.origin = [self.declare_parameter('origin_lat', -35.363261).value,
                       self.declare_parameter('origin_lon', 149.165230).value,
                       self.declare_parameter('origin_alt', 584.0).value]
        # Fastest the drone can really move (m/s). A pose further from the last one than
        # this allows (plus 0.1 m of noise) is a SLAM jump, not motion.
        self.max_speed = self.declare_parameter('max_speed', 3.0).value
        # Armed and no good pose sent for this long (s, wall time): switch to LAND.
        self.lost_timeout = self.declare_parameter('lost_timeout', 1.0).value

        self.mavros_pub = self.create_publisher(PoseStamped, 'mavros/vision_pose/pose', 10)
        self.origin_pub = self.create_publisher(
            GeoPointStamped, 'mavros/global_position/set_gp_origin', 10)
        self.set_mode_client = self.create_client(SetMode, 'mavros/set_mode')
        self.create_subscription(State, 'mavros/state', self.on_mavros_state, 10)
        # MAVROS latches the origin, so a restarted node still learns it is set.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(GeoPointStamped, 'mavros/global_position/gp_origin',
                                 self.on_origin, latched)

        self.mavros_state = State()
        self.origin_set = False
        self.last_sent = None            # (wall time, position) of the last pose sent
        self.slam_untrusted = False      # set after a jump: never send again
        self.land_requested = False
        self.create_timer(1.0, self.send_origin)
        self.create_timer(0.1, self.check_safety)

    def on_mavros_state(self, msg):
        self.mavros_state = msg

    def on_origin(self, msg):
        if not self.origin_set:
            self.origin_set = True
            p = msg.position
            self.get_logger().info(
                f'EKF origin set: {p.latitude:.6f}, {p.longitude:.6f}, {p.altitude:.1f} m')

    def send_origin(self):
        if self.origin_set or not self.mavros_state.connected:
            return
        msg = GeoPointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position.latitude, msg.position.longitude, msg.position.altitude = self.origin
        self.origin_pub.publish(msg)
        self.get_logger().info('Sending EKF origin...', throttle_duration_sec=10.0)

    def send_vision_pose(self, body, position):
        """Send one body pose to ArduPilot, unless SLAM has jumped."""
        if self.slam_untrusted:
            return
        now = time.monotonic()
        if self.last_sent is not None:
            dt = now - self.last_sent[0]
            jump = float(np.linalg.norm(position - self.last_sent[1]))
            if jump > 0.1 + self.max_speed * dt:
                self.slam_untrusted = True
                self.get_logger().error(
                    f'SLAM pose jumped {jump:.2f} m in {dt:.2f} s: ORB-SLAM3 relocalised or '
                    'started a new map. Stopped sending poses to ArduPilot. Restart '
                    'ORB-SLAM3 and this node on the ground to fly again.')
                return
        self.mavros_pub.publish(body)
        self.last_sent = (now, position)

    def check_safety(self):
        """Armed but no good pose sent for lost_timeout: land before the EKF drifts."""
        state = self.mavros_state
        if not state.armed:
            self.land_requested = False
            return
        if self.land_requested or state.mode == 'LAND':
            return
        age = (time.monotonic() - self.last_sent[0]) if self.last_sent else float('inf')
        if age <= self.lost_timeout and not self.slam_untrusted:
            return
        reason = 'SLAM untrusted' if self.slam_untrusted else f'no SLAM pose for {age:.1f} s'
        if self.set_mode_client.service_is_ready():
            self.set_mode_client.call_async(SetMode.Request(custom_mode='LAND'))
            self.land_requested = True
            self.get_logger().error(f'{reason} (tracking: {self.tracking_state}): LANDING')
        else:
            self.get_logger().error(f'{reason}, but /mavros/set_mode is not available',
                                    throttle_duration_sec=2.0)

    def on_tracking_state(self, msg):
        if msg.data == self.tracking_state:
            return
        if self.tracking_state is None:
            self.get_logger().info(f'Connected to ORB-SLAM3, tracking state: {msg.data}')
        elif msg.data == 'OK':
            self.get_logger().info(f'ORB-SLAM3 tracking: {self.tracking_state} -> OK')
        else:
            self.get_logger().warn(f'ORB-SLAM3 tracking: {self.tracking_state} -> {msg.data}')
        self.tracking_state = msg.data

    def check_connection(self):
        if self.receiving and time.monotonic() - self.last_pose_time > self.pose_timeout:
            self.receiving = False
            self.get_logger().warn(
                f'No pose from ORB-SLAM3 for {self.pose_timeout:.0f} s '
                f'(tracking state: {self.tracking_state or "no messages"})')

    def make_tf(self, parent, child, T, stamp=None):
        tf = TransformStamped()
        tf.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        tf.header.frame_id = parent
        tf.child_frame_id = child
        x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
            float(v) for v in T[:3, 3])
        tf.transform.rotation.x, tf.transform.rotation.y = float(x), float(y)
        tf.transform.rotation.z, tf.transform.rotation.w = float(z), float(w)
        return tf

    def on_camera_pose(self, msg):
        T_map_base = camera_pose_to_body_pose(pose_to_matrix(msg.pose), self.T_base_left)
        self.last_pose_time = time.monotonic()
        if not self.receiving:
            self.receiving = True
            x, y, z = T_map_base[:3, 3]
            target = ' and /mavros/vision_pose/pose' if self.send_to_mavros else ''
            self.get_logger().info(
                f'Receiving poses, drone at ({x:.2f}, {y:.2f}, {z:.2f}) m in {self.map_frame}; '
                f'publishing /mabur/slam_pose{target}')

        body = PoseStamped()
        body.header.stamp = msg.header.stamp          # keep the camera image's time
        body.header.frame_id = self.map_frame
        fill_pose(body.pose, T_map_base)
        self.pose_pub.publish(body)
        if self.send_to_mavros:
            self.send_vision_pose(body, T_map_base[:3, 3].copy())

        self.tf_broadcaster.sendTransform(
            self.make_tf(self.map_frame, self.base_frame, T_map_base, msg.header.stamp))

        position = T_map_base[:3, 3]
        if (self.last_path_position is None
                or np.linalg.norm(position - self.last_path_position) >= self.path_step):
            self.last_path_position = position
            self.path.header.stamp = msg.header.stamp
            self.path.poses.append(body)
            self.path_pub.publish(self.path)


def main(args=None):
    rclpy.init(args=args)
    node = SlamToMavros()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Under ros2 launch Ctrl+C arrives twice: don't interrupt the cleanup
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
