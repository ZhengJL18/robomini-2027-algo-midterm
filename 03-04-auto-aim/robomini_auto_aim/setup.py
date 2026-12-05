from glob import glob
import os
from setuptools import find_packages, setup

package_name = "robomini_auto_aim"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ROBOMINI Team",
    maintainer_email="team@robomini.local",
    description="ROBOMINI 2027 auto-aim package for midterm tasks 3 and 4.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "auto_aim_node = robomini_auto_aim.auto_aim_node:main",
            "stage_evaluator = robomini_auto_aim.stage_evaluator:main",
        ],
    },
)
