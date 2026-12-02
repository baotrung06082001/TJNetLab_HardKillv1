source /opt/ros/humble/setup.bash

export ARDUPILOT_HOME="${ARDUPILOT_HOME:-$HOME/ardupilot}"
export ARDUPILOT_GZ_HOME="${ARDUPILOT_GZ_HOME:-$HOME/ardupilot_gazebo}"
export PATH="$ARDUPILOT_HOME/Tools/autotest:$HOME/venv-ardupilot/bin:$PATH"

# ArduPilot plugins and models for Gazebo Harmonic
export GZ_VERSION=harmonic
# Project Gazebo plugins (KsisrPropulsion, GimbalLevel); built via scripts/sim_setup/build_plugins.sh
export GZ_SIM_SYSTEM_PLUGIN_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/sim/gazebo/plugins/build:$ARDUPILOT_GZ_HOME/build${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}"
# Prepend optional DRONE_CHASE_MODEL_DIR (generated camera models) ahead of repo models
export GZ_SIM_RESOURCE_PATH="${DRONE_CHASE_MODEL_DIR:+$DRONE_CHASE_MODEL_DIR:}$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/sim/gazebo/models:$ARDUPILOT_GZ_HOME/models:$ARDUPILOT_GZ_HOME/worlds${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

# Project ROS 2 workspace (if built)
_DC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Fast DDS 64 MB shared-memory profile for 1440x1080 camera frames at 60 Hz over ros_gz_bridge
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$_DC_ROOT/scripts/sim_setup/fastdds_shm.xml}"
[ -f "$_DC_ROOT/ros2_ws/install/setup.bash" ] && source "$_DC_ROOT/ros2_ws/install/setup.bash"
unset _DC_ROOT
