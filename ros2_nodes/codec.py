from __future__ import annotations

import json
import math
from dataclasses import asdict, fields
from typing import Optional

import numpy as np

from core.io_schema import COLUMNS, SCHEMA_TAG, Measurement, PredictionTable
from core.planner_api import PlanTable

# ---- topic and service names
T_MEAS = "/chase/isac/measurement"       # String JSON Measurement (GPS/NED)
T_CAR_TRUTH = "/chase/car/truth"         # nav_msgs/Odometry ENU (simulation ground truth)
T_CAR_EST = "/chase/car/estimate"        # nav_msgs/Odometry ENU (EKF or frozen prediction)
T_PRED = "/chase/prediction"             # String JSON PredictionTable (120 rows, GPS/NED + sigma)
T_PRED_PATH = "/chase/prediction/path"   # nav_msgs/Path ENU (RViz)
T_PLAN = "/chase/plan"                   # String JSON PlanTable (ENU)
T_PLAN_PATH = "/chase/plan/path"         # nav_msgs/Path ENU (RViz)
T_PLAN_PREVIEW = "/chase/plan/preview"   # String JSON PlanTable preview before Go (GUI display only)
T_STATUS = "/chase/status"               # String JSON
T_DRONE_STATE = "/chase/drone/state"     # nav_msgs/Odometry ENU around project Origin (from vehicle_interface)
T_DRONE_READY = "/chase/drone/ready"     # std_msgs/Bool: drone has taken off and holds at ready point
T_CAM_IMAGE = "/chase/camera/image"       # sensor_msgs/Image RGB8 (body-fixed camera)
T_CAM_INFO = "/chase/camera/camera_info"
T_CAM_DET = "/chase/camera/detection"   # String JSON: target detection bbox from detector_node
T_BEHAVIOR = "/chase/behavior"           # std_msgs/String (non-latched): post-breakpoint behavior trigger ("follow" | "last_phase")
T_ZOOM = "/chase/zoom"                   # std_msgs/Float32: desired bbox height / image height (0-1); < 0 disables
T_IMPACT = "/chase/impact"               # std_msgs/String JSON: physical impact event (t_s, d_car_m, pair)
S_GO = "/chase/go"                       # std_srvs/Trigger: start pursuit
FRAME_ENU = "chase_enu"                  # frame_id for project ENU centered at ISAC Origin

_MEAS_FIELDS = {f.name for f in fields(Measurement)}


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ------------------------------------------------------------------ Measurement
def measurement_to_json(m: Measurement) -> str:
    return json.dumps({k: _clean(v) for k, v in asdict(m).items()})


def measurement_from_json(s: str) -> Measurement:
    d = json.loads(s)
    unknown = set(d) - _MEAS_FIELDS
    if unknown:
        raise ValueError(f"unknown fields in Measurement: {sorted(unknown)}")
    return Measurement(**d)


# ------------------------------------------------------------------ PlanTable (ENU)
def plan_to_json(plan: PlanTable) -> str:
    info = {k: v for k, v in plan.info.items() if isinstance(v, (int, float, str, bool, type(None)))}
    return json.dumps(dict(
        t_s=plan.t_s.tolist(), p_enu=plan.p_enu.tolist(), v_enu=plan.v_enu.tolist(), a_enu=plan.a_enu.tolist(),
        yaw_rad=plan.yaw_rad.tolist(), phase=plan.phase.tolist(), t_ref_s=plan.t_ref_s, planner=plan.planner,
        clock=plan.clock, info={k: _clean(v) for k, v in info.items()}))


def plan_from_json(s: str) -> PlanTable:
    d = json.loads(s)
    return PlanTable(t_s=np.array(d["t_s"]), p_enu=np.array(d["p_enu"]), v_enu=np.array(d["v_enu"]),
                     a_enu=np.array(d["a_enu"]), yaw_rad=np.array(d["yaw_rad"]), phase=np.array(d["phase"]),
                     t_ref_s=float(d["t_ref_s"]), planner=d.get("planner", ""), clock=d.get("clock", "SIM"),
                     info=d.get("info", {}))


# ------------------------------------------------------------------ PredictionTable (GPS/NED + sigma)
def prediction_to_json(table: PredictionTable) -> str:
    rows = np.column_stack([getattr(table, c) for c in COLUMNS])
    return json.dumps(dict(schema=SCHEMA_TAG, t_ref_s=table.t_ref_s, clock=table.clock, model=table.model,
                           alt_datum="AMSL", vel_frame="NED", columns=list(COLUMNS), rows=rows.tolist()))


def prediction_rows(s: str) -> np.ndarray:
    """Parse a (120, len(COLUMNS)) array from prediction_to_json output."""
    d = json.loads(s)
    if d["columns"] != list(COLUMNS):
        raise ValueError("prediction table columns do not match current schema")
    return np.array(d["rows"], float)


def status_to_json(st: dict, extra: Optional[dict] = None) -> str:
    d = dict(st, **(extra or {}))
    return json.dumps({k: _clean(v) for k, v in d.items()})


# ------------------------------------------------------------------ camera target detection
DET_KEYS = ("t", "state", "track_id", "conf", "bbox", "width", "height", "pipeline_ms", "latency_ms", "n")


def detection_to_json(d: dict) -> str:
    """Serialize detection dict (t, state, track_id, conf, bbox, width, height, pipeline_ms, latency_ms, n) to JSON."""
    out = {k: d.get(k) for k in DET_KEYS}
    if out["bbox"] is not None:
        out["bbox"] = [float(x) for x in out["bbox"]]
    return json.dumps({k: _clean(v) for k, v in out.items()})


def detection_from_json(s: str) -> dict:
    d = json.loads(s)
    if not isinstance(d, dict) or "t" not in d or "state" not in d:
        raise ValueError("detection JSON missing t/state")
    out = {k: d.get(k) for k in DET_KEYS}
    out["t"] = float(out["t"])
    if out["bbox"] is not None:
        b = [float(x) for x in out["bbox"]]
        if len(b) != 4 or not (b[2] >= b[0] and b[3] >= b[1]):
            raise ValueError(f"invalid bbox: {b}")
        out["bbox"] = b
    return out


def image_from_cdr(raw) -> Optional[tuple]:
    """Decode raw CDR sensor_msgs/Image into (t_s, HxWx3 uint8 RGB), or None for unsupported encodings.

    Avoids rclpy deserialization and extra copies; for rgb8 returns a read-only view over `raw`.
    """
    b = memoryview(raw)
    if len(b) < 4:
        return None
    end = "<" if b[1] & 1 else ">"                     # 0x0001 = CDR little endian, 0x0000 = big endian
    pos = 4

    def u32() -> int:
        nonlocal pos
        pos += (-(pos - 4)) % 4
        v = int.from_bytes(b[pos:pos + 4], "little" if end == "<" else "big")
        pos += 4
        return v

    def string() -> str:
        nonlocal pos
        n = u32()
        s = bytes(b[pos:pos + n]).split(b"\0", 1)[0].decode("ascii", "replace")
        pos += n
        return s

    sec = u32()
    sec = sec - (1 << 32) if sec >= 1 << 31 else sec
    nsec = u32()
    string()                                            # frame_id
    h, w = u32(), u32()
    enc = string()
    pos += 1                                            # is_bigendian (uint8)
    step = u32()
    n = u32()
    if enc not in ("rgb8", "bgr8") or step < 3 * w or n < step * h or pos + n > len(b):
        return None
    a = np.frombuffer(b, np.uint8, count=step * h, offset=pos).reshape(h, step)[:, :3 * w].reshape(h, w, 3)
    if enc == "bgr8":
        a = a[..., ::-1]
    return sec + 1e-9 * nsec, a


def vf_overrides_from_env(env=None) -> dict:
    """Parse DRONE_CHASE_VF overrides into a VisualFollowConfig field dict; raise on unknown fields."""
    import os
    from core.visual_follow import VisualFollowConfig
    s = (os.environ if env is None else env).get("DRONE_CHASE_VF", "").strip()
    if not s:
        return {}
    base = VisualFollowConfig()
    out = {}
    for tok in s.split(","):
        k, v = (x.strip() for x in tok.split("="))
        if not hasattr(base, k):
            raise ValueError(f"DRONE_CHASE_VF: {k} is not a field of VisualFollowConfig")
        d = getattr(base, k)
        out[k] = (v.lower() in ("1", "true", "yes")) if isinstance(d, bool) else type(d)(v)
    return out


def follow_factory_from_env(env=None):
    """Load custom LastPhase factory from DRONE_CHASE_FOLLOW_IMPL='module:callable', or None if unset."""
    import importlib
    import os
    s = (os.environ if env is None else env).get("DRONE_CHASE_FOLLOW_IMPL", "").strip()
    if not s:
        return None
    mod, sep, name = s.partition(":")
    if not sep or not mod or not name:
        raise ValueError(f"DRONE_CHASE_FOLLOW_IMPL must have format 'module:name', got {s!r}")
    f = getattr(importlib.import_module(mod), name)
    if not callable(f):
        raise ValueError(f"DRONE_CHASE_FOLLOW_IMPL: {s} is not callable")
    return f


def drop_windows_from_env(env=None) -> list:
    """Parse DRONE_CHASE_DROP_DET='a:b,...' into detection dropout windows (seconds after behavior start)."""
    import os
    s = (os.environ if env is None else env).get("DRONE_CHASE_DROP_DET", "").strip()
    out = []
    for tok in filter(None, (x.strip() for x in s.split(","))):
        a, b = (float(x) for x in tok.split(":"))
        if b <= a:
            raise ValueError(f"DRONE_CHASE_DROP_DET: empty window {tok!r}")
        out.append((a, b))
    return out
