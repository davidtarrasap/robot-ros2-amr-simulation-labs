from setuptools import find_packages, setup

package_name = "amr_corner_test"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ros",
    maintainer_email="sergiojimenezromero4@gmail.com",
    description="Test for corner detection in a maze with LIDAR",
    license="Apache License 2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": ["corner_finder = amr_corner_test.corner_finder_node:main"],
    },
)
