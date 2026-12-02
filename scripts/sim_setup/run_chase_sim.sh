#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$HERE/env.sh"
set -u

HEADLESS=""; RVIZ=0; GO_AFTER=8; RUN_AFTER_GO=0; CLOSED=false; SCENARIO=straight_long; EXTRA=(); MODEL_DIR=""
SCN_P=(); VI_P=(); VEHICLE=iris; SPAWN=5,5; DETECT=""; TARGET=iris
DETECT_DIR="${DETECT_DIR:-$ROOT/Drone Detection}"; DETECT_PY="${DETECT_PY:-$DETECT_DIR/.venv/bin/python}"
DETECT_MODEL="${DETECT_MODEL-weights/best.pt}"
while [ $# -gt 0 ]; do
  case "$1" in
    --headless) HEADLESS=--headless ;;
    --rviz) RVIZ=1 ;;
    --go-after) GO_AFTER="$2"; shift ;;
    --run-after-go) RUN_AFTER_GO="$2"; shift ;;
    --open-loop) CLOSED=false ;;     # default open-loop: freeze prediction table after Go
    --closed-loop) CLOSED=true ;;    # closed-loop: keep feeding EKF after Go
    --scenario) SCENARIO="$2"; shift ;;
    --model-dir) MODEL_DIR="$2"; shift ;;
    --scn-param) SCN_P+=(-p "$2"); shift ;;
    --vi-param) VI_P+=(-p "$2"); shift ;;
    --vehicle) VEHICLE="$2"; shift ;;
    --spawn) SPAWN="$2"; shift ;;
    --target) TARGET="$2"; shift ;;
    --detect) DETECT=gpu; case "${2:-}" in gpu|cpu) DETECT="$2"; shift ;; esac ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac; shift
done

export LOG_DIR="${LOG_DIR:-/tmp/drone_chase_sim}"; mkdir -p "$LOG_DIR"
if [ -z "$MODEL_DIR" ]; then         # no --model-dir: generate camera model matching chase_node PlannerParams
  MODEL_DIR="$LOG_DIR/models"        # including planner.cam_* overrides passed after --
  (cd "$ROOT" && "$ROOT/.venv/bin/python" -m sim.gazebo_model --out "$MODEL_DIR" --vehicle "$VEHICLE" ${EXTRA[@]+"${EXTRA[@]}"})
fi
# env.sh (including re-sourcing in run_gz_sitl.sh) prepends this directory to GZ_SIM_RESOURCE_PATH
export DRONE_CHASE_MODEL_DIR="$(realpath "$MODEL_DIR")"
set +u; source "$HERE/env.sh"; set -u     # ROS setup.bash is incompatible with set -u
# Isolate gz-transport from other Gazebo instances on this host so /clock is not mixed
export GZ_PARTITION="${GZ_PARTITION:-drone_chase}"
PY="$ROOT/.venv/bin/python"
WORLD="$ROOT/sim/gazebo/worlds/chase.sdf"
SITL_PARAMS="$ROOT/sim/gazebo/chase_sitl.parm"
# Project C++ plugins: GimbalLevel (pitch gimbal), PropSpin (visual-only target prop spin), KsisrPropulsion (KSISR)
[ -f "$ROOT/sim/gazebo/plugins/build/libGimbalLevel.so" ] && [ -f "$ROOT/sim/gazebo/plugins/build/libPropSpin.so" ] || bash "$HERE/build_plugins.sh"
GZ_DRONE_NAME="$VEHICLE"
case "$VEHICLE" in
  iris) ;;
  ksisr)   # world chase.sdf with KSISR interceptor (Gazebo entity name "KSISR"); SITL params = chase_sitl.parm + ksisr_sitl.parm
    GZ_DRONE_NAME="KSISR"
    [ -f "$ROOT/sim/gazebo/plugins/build/libKsisrPropulsion.so" ] || bash "$HERE/build_plugins.sh"   # C++ propulsion plugin
    SPAWN_Z=$(cd "$ROOT" && "$PY" -c "from sim.gazebo_vehicle import spawn_z; print(spawn_z())")
    sed -e 's#<uri>model://iris_fixed_cam</uri>#<uri>model://ksisr_fixed_cam</uri>#' -e 's#<name>iris</name>#<name>KSISR</name>#' \
        -e "s#<pose degrees=\"true\">5 5 0.195 0 0 90</pose>#<pose degrees=\"true\">5 5 $SPAWN_Z 0 0 90</pose>#" \
        "$WORLD" > "$LOG_DIR/chase_ksisr.sdf"
    grep -q "model://ksisr_fixed_cam" "$LOG_DIR/chase_ksisr.sdf" && grep -q "5 5 $SPAWN_Z " "$LOG_DIR/chase_ksisr.sdf" \
      || { echo "failed to generate KSISR world from $WORLD" >&2; exit 2; }
    WORLD="$LOG_DIR/chase_ksisr.sdf"
    cat "$SITL_PARAMS" "$ROOT/sim/gazebo/ksisr_sitl.parm" > "$LOG_DIR/sitl_ksisr.parm"
    SITL_PARAMS="$LOG_DIR/sitl_ksisr.parm" ;;
  *) echo "--vehicle iris|ksisr, got $VEHICLE" >&2; exit 2 ;;
esac
SPAWN_E="${SPAWN%%,*}"; SPAWN_N="${SPAWN#*,}"
[[ "$SPAWN_E" =~ ^-?[0-9]+(\.[0-9]+)?$ && "$SPAWN_N" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || { echo "--spawn E,N (numeric), got $SPAWN" >&2; exit 2; }
if [ "$SPAWN_E,$SPAWN_N" != "5,5" ]; then      # relocate drone in world copy while preserving model spawn height
  sed -E "s#<pose degrees=\"true\">5 5 ([0-9.]+) 0 0 90</pose>#<pose degrees=\"true\">$SPAWN_E $SPAWN_N \1 0 0 90</pose>#" \
      "$WORLD" > "$LOG_DIR/chase_spawn.sdf"
  grep -q "<pose degrees=\"true\">$SPAWN_E $SPAWN_N " "$LOG_DIR/chase_spawn.sdf" || { echo "failed to relocate drone in $WORLD" >&2; exit 2; }
  WORLD="$LOG_DIR/chase_spawn.sdf"
fi
case "$TARGET" in
  iris) TARGET_MODEL=target_iris ;; vtol) TARGET_MODEL=target_vtol ;; plane) TARGET_MODEL=target_cessna ;;
  wing) TARGET_MODEL=target_zephyr ;; car) TARGET_MODEL=target_car ;;
  shahed129) TARGET_MODEL=target_shahed129 ;; mohajer2) TARGET_MODEL=target_mohajer2 ;;
  ababil1) TARGET_MODEL=target_ababil1 ;; shahed171) TARGET_MODEL=target_shahed171 ;;
  shahed107) TARGET_MODEL=target_shahed107 ;; shahed136) TARGET_MODEL=target_shahed136 ;;
  *) echo "--target iris|vtol|plane|wing|shahed129|mohajer2|ababil1|shahed171|shahed107|shahed136|car, got $TARGET" >&2; exit 2 ;;
esac
if [ "$TARGET_MODEL" != target_iris ]; then     # swap target visual model in world copy (entity remains "car")
  [ -f "$ROOT/sim/gazebo/models/$TARGET_MODEL/model.sdf" ] || { echo "missing model $TARGET_MODEL (run: python -m sim.gazebo_targets)" >&2; exit 2; }
  sed "s#<uri>model://target_iris</uri>#<uri>model://$TARGET_MODEL</uri>#" "$WORLD" > "$LOG_DIR/chase_target.sdf"
  grep -q "model://$TARGET_MODEL" "$LOG_DIR/chase_target.sdf" || { echo "failed to replace target model in $WORLD" >&2; exit 2; }
  WORLD="$LOG_DIR/chase_target.sdf"
fi
echo "Gazebo drone: $VEHICLE, spawned at ENU ($SPAWN_E, $SPAWN_N); target: $TARGET ($TARGET_MODEL)"

# Origin (configs/origin.json) must match world <spherical_coordinates>; SITL home = Origin
# (JSON backend treats Gazebo coordinates as offsets from home).
HOME_STR=$(cd "$ROOT" && "$PY" - "$WORLD" <<'EOF'
import json, re, sys
o = json.load(open("configs/origin.json"))
w = open(sys.argv[1]).read()
get = lambda tag: float(re.search(f"<{tag}>([^<]+)</{tag}>", w).group(1))
lat, lon, el = get("latitude_deg"), get("longitude_deg"), get("elevation")
if max(abs(lat - o["lat_deg"]), abs(lon - o["lon_deg"])) > 1e-7 or abs(el - o["alt_m"]) > 1e-3:
    sys.exit(f"world spherical_coordinates ({lat}, {lon}, {el}) != configs/origin.json {o}")
print(f"{o['lat_deg']},{o['lon_deg']},{o['alt_m']},0")
EOF
)
echo "SITL home = Origin = $HOME_STR"

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done
  for _ in $(seq 1 150); do   # 15 s > 5 s grace in run_gz_sitl.sh so it can stop SITL/gz/MAVROS cleanly
    alive=0; for p in "${PIDS[@]}"; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break; sleep 0.1
  done
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

setsid bash "$HERE/run_gz_sitl.sh" $HEADLESS --world "$WORLD" --home "$HOME_STR" --params "$SITL_PARAMS" \
  > "$LOG_DIR/stack.out" 2>&1 & PIDS+=($!)
# Bridge /clock and camera topics from Gazebo to ROS 2
setsid ros2 run ros_gz_bridge parameter_bridge /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
  /chase/camera/image@sensor_msgs/msg/Image[gz.msgs.Image /chase/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo \
  > "$LOG_DIR/bridge.log" 2>&1 & PIDS+=($!)
# Static TF: chase_enu -> chase_isac_station (antenna at U = 15 m)
setsid ros2 run tf2_ros static_transform_publisher --z 15 --frame-id chase_enu --child-frame-id chase_isac_station \
  > "$LOG_DIR/tf.log" 2>&1 & PIDS+=($!)
if [ -z "$HEADLESS" ]; then
  # Attach Gazebo GUI follow camera behind/above the drone once GUI is ready
  ( for _ in $(seq 1 60); do
      gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 1000 \
        --req "data: \"$GZ_DRONE_NAME\"" 2>/dev/null | grep -q true && break; sleep 1
    done
    gz service -s /gui/follow/offset --reqtype gz.msgs.Vector3d --reptype gz.msgs.Boolean --timeout 2000 \
      --req 'x: -30, y: 0, z: 15' ) > "$LOG_DIR/gui_follow.log" 2>&1 &
fi
sleep 5

ROS=(--ros-args -p use_sim_time:=true)
cd "$ROOT"
setsid "$PY" -m ros2_nodes.vehicle_interface_node "${ROS[@]}" "${VI_P[@]}" > "$LOG_DIR/vehicle_interface.log" 2>&1 & PIDS+=($!)
setsid "$PY" -m ros2_nodes.scenario_node "${ROS[@]}" -p scenario:="$SCENARIO" "${SCN_P[@]}" > "$LOG_DIR/scenario.log" 2>&1 & PIDS+=($!)
setsid "$PY" -m ros2_nodes.chase_node "${ROS[@]}" -p auto_go_after_s:="$GO_AFTER" -p closed_loop:=$CLOSED "${EXTRA[@]}" \
  > "$LOG_DIR/chase.log" 2>&1 & PIDS+=($!)
if [ -n "$DETECT" ]; then
  if [ -x "$DETECT_PY" ]; then
    DET_P=(); [ -n "${DETECT_MODEL:-}" ] && DET_P=(-p model:="$DETECT_MODEL")
    setsid "$DETECT_PY" -m ros2_nodes.detector_node "${ROS[@]}" -p compute:="$DETECT" -p detector_dir:="$DETECT_DIR" \
      "${DET_P[@]}" > "$LOG_DIR/detector.log" 2>&1 & PIDS+=($!)
  else
    echo "--detect: $DETECT_PY not found (Drone Detection venv) -> skipping detector" >&2
  fi
fi
if [ "$RVIZ" = 1 ]; then
  setsid rviz2 -d "$ROOT/sim/gazebo/chase.rviz" > "$LOG_DIR/rviz.log" 2>&1 & PIDS+=($!)
fi
echo "Running; logs in $LOG_DIR. Press Ctrl+C to stop."

# Run monitor in foreground so --run-after-go > 0 exits and triggers cleanup
"$PY" -m ros2_nodes.chase_monitor "${ROS[@]}" -p out_dir:="$LOG_DIR" -p run_after_go_s:="$RUN_AFTER_GO" "${EXTRA[@]}" \
  2>&1 | tee "$LOG_DIR/monitor.log"
