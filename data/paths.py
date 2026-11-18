"""Default dataset location; override with --data-root on another machine."""

import os

DEFAULT_DATA_ROOT = os.environ.get("LUNAR_DATA_ROOT", "/home/DataDisk/zsfang/lunarRM")
