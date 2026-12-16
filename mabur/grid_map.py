"""2D occupancy grid of the warehouse from ORB-SLAM3's map points.

ORB-SLAM3 publishes its map points (frame orb_map, about once per second). This node moves
them into the map frame, keeps the points between min_height and max_height (so the floor
and the ceiling are left out), and projects them down onto a grid. A cell with at least
min_points points is occupied. Everything else is 0: ORB-SLAM only gives points on
obstacles, so the grid can't tell free space from space it has not seen.

Subscribes:  /orb_slam3/map_points   sensor_msgs/PointCloud2 (frame orb_map)
             TF map -> orb_map       (static, from slam_to_mavros)
Publishes:   /mabur/grid             nav_msgs/OccupancyGrid (frame map, latched for RViz)
"""

import signal

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from tf2_ros import Buffer, TransformException, TransformListener

OCCUPIED = 100
FREE = 0


def transform_to_matrix(transform):
    t, q = transform.translation, transform.rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class GridMap(Node):

    def __init__(self):
        super().__init__('grid_map')
        self.map_frame = self.declare_parameter('map_frame', 'map').value
        self.resolution = self.declare_parameter('resolution', 0.1).value   # m per cell
        # Height band in the map frame (z = 0 at take-off, the floor is about 0.2 m below).
        self.min_height = self.declare_parameter('min_height', 0.3).value
        self.max_height = self.declare_parameter('max_height', 5.0).value
        # Points needed in a cell to call it occupied. ORB-SLAM's map is sparse, so 1 by
        # default; raise it to filter stray points.
        self.min_points = self.declare_parameter('min_points', 1).value
        self.margin = self.declare_parameter('margin', 1.0).value           # m around the points

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Latched, so RViz gets the last grid even if it starts later.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = self.create_publisher(OccupancyGrid, 'mabur/grid', latched)
        self.create_subscription(PointCloud2, 'orb_slam3/map_points', self.on_points, 1)
        self.published_once = False
        self.get_logger().info(
            f'Waiting for /orb_slam3/map_points (resolution {self.resolution} m, '
            f'height {self.min_height} to {self.max_height} m)')

    def on_points(self, msg):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, msg.header.frame_id, Time(), timeout=Duration(seconds=0.5))
        except TransformException as e:
            self.get_logger().warn(
                f'No TF {self.map_frame} -> {msg.header.frame_id} (is slam_to_mavros '
                f'running?): {e}', throttle_duration_sec=5.0)
            return

        points = read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if len(points) == 0:
            return
        T = transform_to_matrix(tf.transform)
        points = points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]

        in_band = (points[:, 2] >= self.min_height) & (points[:, 2] <= self.max_height)
        xy = points[in_band, :2]
        if len(xy) == 0:
            return

        grid = self.make_grid(xy, msg.header.stamp)
        self.grid_pub.publish(grid)
        if not self.published_once:
            self.published_once = True
            self.get_logger().info(
                f'Publishing /mabur/grid: {grid.info.width} x {grid.info.height} cells '
                f'from {len(xy)} of {len(points)} map points')

    def make_grid(self, xy, stamp):
        res = self.resolution
        # Grid bounds: around all points and the take-off spot, snapped to whole cells.
        lo = np.floor((np.minimum(xy.min(axis=0), 0.0) - self.margin) / res) * res
        hi = np.ceil((np.maximum(xy.max(axis=0), 0.0) + self.margin) / res) * res
        width, height = (int(round(v)) for v in (hi - lo) / res)

        cells = np.floor((xy - lo) / res).astype(int)
        counts = np.zeros((height, width), dtype=np.int32)       # row = y, column = x
        np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)

        grid = OccupancyGrid()
        grid.header.stamp = stamp
        grid.header.frame_id = self.map_frame
        grid.info.map_load_time = stamp
        grid.info.resolution = float(res)
        grid.info.width, grid.info.height = width, height
        grid.info.origin.position.x = float(lo[0])
        grid.info.origin.position.y = float(lo[1])
        grid.info.origin.orientation.w = 1.0
        data = np.where(counts >= self.min_points, OCCUPIED, FREE).astype(np.int8)
        grid.data = data.ravel().tolist()                        # row-major, starting at origin
        return grid


def main(args=None):
    rclpy.init(args=args)
    node = GridMap()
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
