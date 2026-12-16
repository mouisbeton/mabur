"""Start ArduPilot SITL in its own terminal window, with our parameters."""

import os

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

# MAVProxy ignores its window being closed (Ctrl+C here, or the X button) and would keep
# running and block the next start. So watch the window ($PPID is xterm) and, once it is
# gone, stop everything that was started in it.
STOP_WITH_WINDOW = (
    "(trap '' HUP TERM; while kill -0 $PPID 2>/dev/null; do sleep 1; done; "
    'kill -TERM 0; sleep 2; kill -KILL 0) & ')
# If SITL stops by itself, keep the window open so the error can be read
RUN_IN_WINDOW = STOP_WITH_WINDOW + '"$@"; read -p "SITL stopped. Press Enter to close."'


def start_sitl(context):
    """Build the sim_vehicle.py command from the launch arguments."""
    def arg(name):
        return os.path.expanduser(LaunchConfiguration(name).perform(context))

    params = ['iris_oakd.parm']
    if arg('gps') == 'false':
        params.append('iris_oakd_nogps.parm')
    param_files = [os.path.join(arg('sim_dir'), 'config', name) for name in params]
    for path in param_files:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'{path} not found, set sim_dir:=<workspace>/sim')

    ardupilot = arg('ardupilot_dir')
    cmd = [os.path.join(ardupilot, 'Tools', 'autotest', 'sim_vehicle.py'),
           '-v', 'ArduCopter', '-f', 'gazebo-iris', '--model', 'JSON', '--console', '--map']
    if arg('wipe') == 'true':
        cmd.append('-w')
    cmd += [f'--add-param-file={path}' for path in param_files]

    # ros2 launch can't pass on what you type, so MAVProxy needs its own terminal.
    return [ExecuteProcess(cmd=['xterm', '-T', 'ArduPilot SITL', '-e',
                                'bash', '-c', RUN_IN_WINDOW, 'sitl'] + cmd,
                           cwd=ardupilot, output='screen')]


def generate_launch_description():
    """Return the launch description."""
    # <workspace>/install/mabur -> <workspace>/sim
    sim_dir = os.path.realpath(
        os.path.join(get_package_prefix('mabur'), '..', '..', 'sim'))
    return LaunchDescription([
        DeclareLaunchArgument('gps', default_value='false', choices=['true', 'false'],
                              description='false: fly on the ORB-SLAM3 pose. '
                                          'Use the same value for slam.launch.py'),
        DeclareLaunchArgument('wipe', default_value='true', choices=['true', 'false'],
                              description='Forget the parameters of the last run; '
                                          'needed when gps changes'),
        DeclareLaunchArgument('sim_dir', default_value=sim_dir,
                              description="The workspace's sim folder"),
        DeclareLaunchArgument('ardupilot_dir', default_value='~/ardupilot'),
        OpaqueFunction(function=start_sitl),
    ])
