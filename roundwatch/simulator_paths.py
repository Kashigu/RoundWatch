"""Make the simulator's Python modules importable: import this before carla, sumo_integration or traci.

CARLA's co-simulation bridge (``sumo_integration``), SUMO's ``traci`` and the map builder in ``tools/``
are not installed packages: Python finds them only once their folders are on ``sys.path``. Importing
this module adds those folders (from ``.env``, see roundwatch/paths.py), so a module can keep all of
its imports in one block at the top:

    import roundwatch.simulator_paths  # noqa: F401  (must come before the simulator imports)
    import carla
    from sumo_integration.bridge_helper import BridgeHelper
"""

from __future__ import annotations

import sys

from roundwatch.paths import PROJECT_ROOT, configure_sumo_environment, configured_path

# Constants
CARLA_ROOT = configured_path("CARLA_ROOT")
SUMO_HOME = configure_sumo_environment()
CARLA_BRIDGE_DIR = CARLA_ROOT / "Co-Simulation" / "Sumo"  # sumo_integration
SUMO_TOOLS_DIR = SUMO_HOME / "tools"  # traci, sumolib
TOOLS_DIR = PROJECT_ROOT / "tools"  # build_roundabout_2lane (the map and route builder)

for module_dir in (str(CARLA_BRIDGE_DIR), str(SUMO_TOOLS_DIR), str(PROJECT_ROOT)):
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
if str(TOOLS_DIR) not in sys.path:
    sys.path.append(str(TOOLS_DIR))  # appended: its scripts must not shadow real packages
