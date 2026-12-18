from setuptools import setup

package_name = "armcell_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Minal Shinde",
    maintainer_email="minalpshinde0@gmail.com",
    description="ROS 2 interface for the armcell pick-and-place simulation",
    license="MIT",
    entry_points={"console_scripts": ["arm_node = armcell_ros.arm_node:main"]},
)
