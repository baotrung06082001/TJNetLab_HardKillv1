#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
set -u

HEADLESS=0; MAVROS=1; WORLD=iris_runway.sdf; SITL_HOME=""; EXTRA_PARAMS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --headless) HEADLESS=1 ;;
    --no-mavros) MAVROS=0 ;;
    --world) WORLD="$2"; shift ;;
    --home) SITL_HOME="$2"; shift ;;
    --params) EXTRA_PARAMS="$2"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac; shift
done

LOG_DIR="${LOG_DIR:-/tmp/drone_chase_sim}"; mkdir -p "$LOG_DIR"
PIDS=()
# Each service runs in its own session (setsid): TERM the process group, wait up to 5 s, then KILL survivors.
cleanup() {
  trap - EXIT INT TERM
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done
  for _ in $(seq 1 50); do
    alive=0; for p in "${PIDS[@]}"; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break; sleep 0.1
  done
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

GZ_ARGS=(-r -v2 "$WORLD"); [ "$HEADLESS" = 1 ] && GZ_ARGS=(-s --headless-rendering "${GZ_ARGS[@]}")
setsid gz sim "${GZ_ARGS[@]}" > "$LOG_DIR/gz.log" 2>&1 & PIDS+=($!)
echo "gazebo pid ${PIDS[-1]} (log $LOG_DIR/gz.log)"

DEFAULTS="$ARDUPILOT_HOME/Tools/autotest/default_params/copter.parm,$ARDUPILOT_HOME/Tools/autotest/default_params/gazebo-iris.parm"
[ -n "$EXTRA_PARAMS" ] && DEFAULTS="$DEFAULTS,$(realpath "$EXTRA_PARAMS")"
HOME_ARGS=(); [ -n "$SITL_HOME" ] && HOME_ARGS=(--home "$SITL_HOME")

# Run SITL inside LOG_DIR with -w so eeprom.bin starts clean on every launch.
setsid bash -c 'cd "$0" && exec "$@"' "$LOG_DIR" "$ARDUPILOT_HOME/build/sitl/bin/arducopter" --model JSON --speedup 1 -I0 -w --serial0 udpclient:127.0.0.1:14550 \
    --defaults "$DEFAULTS" "${HOME_ARGS[@]}" \
    > "$LOG_DIR/sitl.log" 2>&1 & PIDS+=($!)
echo "sitl pid ${PIDS[-1]} (log $LOG_DIR/sitl.log)"

if [ "$MAVROS" = 1 ]; then
  setsid ros2 launch mavros apm.launch fcu_url:=udp://:14550@ tgt_system:=1 namespace:=mavros > "$LOG_DIR/mavros.log" 2>&1 & PIDS+=($!)
  echo "mavros pid ${PIDS[-1]} (log $LOG_DIR/mavros.log)"
fi

echo "Running. Press Ctrl+C to stop."
wait
