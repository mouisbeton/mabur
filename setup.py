from glob import glob

from setuptools import find_packages, setup

package_name = 'mabur'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mouisbeton',
    maintainer_email='mouisbeton@users.noreply.github.com',
    description='Copter mission for the ORB-SLAM warehouse project: SLAM-to-MAVROS bridge, waypoint mission, launch files and configs',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'slam_to_mavros = mabur.slam_to_mavros:main',
            'mission = mabur.mission:main',
            'grid_map = mabur.grid_map:main',
        ],
    },
)
