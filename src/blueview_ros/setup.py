import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'blueview_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, package_name, 'sdk'),
            glob(os.path.join(package_name, 'sdk', '*.so*'))),
    ],
    package_data={
        package_name + '.core': ['*.yaml', 'data/*.mat'],
        package_name + '.sdk': ['*.so*'],
    },
    include_package_data=True,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='joo',
    maintainer_email='hmhj86@gmail.com',
    description='Blueview Sonar ROS 2 Node',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sonar_node = blueview_ros.nodes.sonar_node:main',
            'gnss_node = blueview_ros.nodes.gnss_node:main',
            'republish_node = blueview_ros.nodes.republish_node:main',
            'processing_node = blueview_ros.nodes.processing_node:main',
            'visualization_node = blueview_ros.nodes.visualization_node:main',
        ],
    },
)
