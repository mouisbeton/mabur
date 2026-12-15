"""Turn ORB-SLAM3's left-camera pose into the drone's pose.

ORB-SLAM3 publishes the pose of the left camera in its own frame ``orb_map``: the left
camera's optical frame (x right, y down, z forward) at the first tracked image.

This node converts it into the pose of the drone body ``base_link`` (x forward, y left,
z up) in a frame ``map`` whose origin is the drone body at that first image, i.e. the
take-off spot and heading. It also publishes the TF frames RViz needs.

    camera pose (orb_map)  ->  body pose (map)
    T_map_base = M * T_orb_cam * M^-1,   M = pose of the left camera in base_link

Subscribes:  /orb_slam3/camera_pose      geometry_msgs/PoseStamped
Publishes:   /mabur/slam_pose            geometry_msgs/PoseStamped  (frame map)
             /mabur/slam_path            nav_msgs/Path              (frame map)
             /mavros/vision_pose/pose    geometry_msgs/PoseStamped  (only if send_to_mavros)
             TF  map -> base_link        (every pose)
             TF  map -> orb_map, base_link -> oakd_*_optical_frame  (static)
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path
from rclpy.node import Node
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
        # Forward the body pose to ArduPilot. Off until GPS-free flight (step 3 of the plan).
        self.send_to_mavros = self.declare_parameter('send_to_mavros', False).value

        # Left camera (ORB-SLAM's reference camera) is half a baseline to the left.
        left = oakd_position + [0.0, baseline / 2, 0.0]
        right = oakd_position - [0.0, baseline / 2, 0.0]
        self.T_base_left = make_transform(R_BODY_OPTICAL, left)

        self.pose_pub = self.create_publisher(PoseStamped, 'mabur/slam_pose', 10)
        self.path_pub = self.create_publisher(Path, 'mabur/slam_path', 10)
        self.mavros_pub = (self.create_publisher(PoseStamped, 'mavros/vision_pose/pose', 10)
                           if self.send_to_mavros else None)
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
        self.get_logger().info(
            f'Waiting for /orb_slam3/camera_pose (send_to_mavros={self.send_to_mavros})')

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
        if self.mavros_pub is not None:
            self.mavros_pub.publish(body)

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
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
