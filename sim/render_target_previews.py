from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sim.gazebo_targets import TARGETS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "gui" / "assets" / "targets"

# (max_dim_m, center_z_offset_m, az_deg, el_deg, dim_badge)
PREVIEW_SPECS: Dict[str, Tuple[float, float, float, float, str]] = {
    "iris":      (0.60,  0.00, 38.0, 26.0, "0.55 × 0.55 m"),
    "vtol":      (2.15,  0.00, 38.0, 24.0, "1.2 × 2.1 m"),
    "plane":     (1.15,  0.00, 38.0, 22.0, "0.9 × 1.1 m"),
    "wing":      (1.55,  0.00, 40.0, 26.0, "0.8 × 1.5 m"),
    "shahed129": (16.2,  0.40, 34.0, 24.0, "8.0 × 16.0 m"),
    "mohajer2":  (3.90,  0.20, 38.0, 24.0, "2.9 × 3.8 m"),
    "ababil1":   (3.40,  0.22, 38.0, 24.0, "2.9 × 3.3 m"),
    "shahed171": (12.2,  0.25, 36.0, 28.0, "4.6 × 12.0 m"),
    "shahed107": (3.10,  0.05, 38.0, 26.0, "2.5 × 3.0 m"),
    "shahed136": (3.65,  0.05, 42.0, 28.0, "3.5 × 2.5 m"),
    "car":       (4.70,  0.72, 36.0, 20.0, "4.5 × 1.8 m"),
}

CARD_W, CARD_H = 360, 240
BANNER_H = 34
RAW_W, RAW_H = 640, 480


def _studio_world_sdf() -> str:
    """Build a single Gazebo world placing all 11 targets at isolated sky stations with dedicated cameras."""
    blocks = []
    for idx, (key, (model_dir, _label)) in enumerate(TARGETS.items()):
        max_dim, z_off, az_deg, el_deg, _badge = PREVIEW_SPECS.get(key, (3.0, 0.0, 38.0, 24.0, ""))
        mx, my, mz = idx * 120.0, 0.0, 60.0
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        dist = max(1.65 * max_dim, 0.95)
        cx = mx + dist * math.cos(el) * math.cos(az)
        cy = my + dist * math.cos(el) * math.sin(az)
        cz = (mz + z_off) + dist * math.sin(el)
        yaw = az + math.pi
        pitch = el
        blocks.append(f"""
    <include>
      <uri>model://{model_dir}</uri>
      <name>tgt_{key}</name>
      <static>true</static>
      <pose>{mx:.3f} {my:.3f} {mz:.3f} 0 0 0</pose>
    </include>
    <model name="cam_{key}">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} {cz:.4f} 0 {pitch:.6f} {yaw:.6f}</pose>
      <link name="cam_link">
        <sensor name="preview_cam" type="camera">
          <topic>/preview/{key}</topic>
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <camera>
            <horizontal_fov>0.72</horizontal_fov>
            <image><width>{RAW_W}</width><height>{RAW_H}</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>200</far></clip>
          </camera>
        </sensor>
      </link>
    </model>""")

    models_xml = "\n".join(blocks)
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="preview_studio">
    <physics name="fast" type="ignored"><max_step_size>0.01</max_step_size><real_time_factor>0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <scene>
      <ambient>0.72 0.75 0.80 1</ambient>
      <background>1.0 0.0 1.0 1</background>
      <shadows>false</shadows>
    </scene>
    <light type="directional" name="key_light">
      <cast_shadows>false</cast_shadows>
      <direction>-0.45 -0.45 -0.77</direction>
      <diffuse>1.0 0.99 0.96 1</diffuse>
      <specular>0.6 0.6 0.6 1</specular>
    </light>
    <light type="directional" name="fill_light">
      <cast_shadows>false</cast_shadows>
      <direction>0.65 0.35 -0.40</direction>
      <diffuse>0.60 0.66 0.76 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
    </light>
    <light type="directional" name="rim_light">
      <cast_shadows>false</cast_shadows>
      <direction>0.30 -0.50 0.65</direction>
      <diffuse>0.55 0.62 0.72 1</diffuse>
      <specular>0.4 0.4 0.4 1</specular>
    </light>
{models_xml}
  </world>
</sdf>
"""


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _compose_high_contrast_card(rgb: np.ndarray, title: str, badge: str) -> Image.Image:
    """Extract magenta chromakey foreground, auto-frame, add rim contrast halo and caption banner."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    # Chromakey distance from pure magenta (255, 0, 255): smooth alpha mask + magenta despill
    magenta_score = np.minimum(r, b) - g
    bg_mask = (r > 165.0) & (b > 165.0) & (g < 95.0) & (magenta_score > 110.0)
    fg_mask = ~bg_mask

    # Soft despill on edge pixels to remove any magenta anti-aliasing fringe
    alpha = np.where(fg_mask, 255.0, 0.0)
    fringe = fg_mask & (magenta_score > 45.0)
    clean_rgb = rgb.astype(np.float32).copy()
    if np.any(fringe):
        cap = np.maximum(g[fringe] + 20.0, 0.5 * (r[fringe] + b[fringe]) - 0.65 * magenta_score[fringe])
        clean_rgb[fringe, 0] = np.minimum(r[fringe], cap)
        clean_rgb[fringe, 2] = np.minimum(b[fringe], cap)
        # Soften alpha slightly on heavy magenta fringe
        alpha[fringe] = np.clip(255.0 * (1.0 - (magenta_score[fringe] - 45.0) / 85.0), 40.0, 255.0)

    # Mild visibility lift for very dark bodies (iris / shahed107) while preserving highlight contrast
    if np.any(fg_mask):
        fg_lum = float(np.mean(0.299 * clean_rgb[fg_mask, 0] + 0.587 * clean_rgb[fg_mask, 1] + 0.114 * clean_rgb[fg_mask, 2]))
        if fg_lum < 75.0:
            gain = min(1.55, 82.0 / max(fg_lum, 20.0))
            clean_rgb[fg_mask] = np.clip(clean_rgb[fg_mask] * gain + 10.0, 0.0, 255.0)

    rgba = np.dstack([np.clip(clean_rgb, 0, 255).astype(np.uint8), alpha.astype(np.uint8)])

    # Tight foreground crop with generous margin
    ys, xs = np.where(alpha > 30)
    if xs.size == 0:
        raise RuntimeError(f"Empty foreground rendered for {title!r}")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = max(8, int(0.06 * max(x1 - x0, y1 - y0)))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(rgb.shape[1], x1 + pad), min(rgb.shape[0], y1 + pad)
    crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")

    # Studio backdrop: high-contrast deep slate radial gradient + subtle blueprint grid
    view_h = CARD_H - BANNER_H
    yy, xx = np.mgrid[0:CARD_H, 0:CARD_W]
    nx = (xx - 0.5 * CARD_W) / (0.62 * CARD_W)
    ny = (yy - 0.45 * view_h) / (0.70 * view_h)
    rad = np.clip(np.sqrt(nx * nx + ny * ny), 0.0, 1.0)
    bg = np.zeros((CARD_H, CARD_W, 3), dtype=np.uint8)
    bg[:, :, 0] = (34.0 - 19.0 * rad).astype(np.uint8)
    bg[:, :, 1] = (49.0 - 25.0 * rad).astype(np.uint8)
    bg[:, :, 2] = (70.0 - 34.0 * rad).astype(np.uint8)
    # Faint engineering grid lines
    bg[::24, :, :] = np.clip(bg[::24, :, :].astype(np.int16) + 9, 0, 255).astype(np.uint8)
    bg[:, ::24, :] = np.clip(bg[:, ::24, :].astype(np.int16) + 9, 0, 255).astype(np.uint8)
    card = Image.fromarray(bg, mode="RGB").convert("RGBA")

    # Scale foreground to fill ~82% of the upper viewport cleanly
    max_w, max_h = int(CARD_W * 0.86), int(view_h * 0.84)
    scale = min(max_w / max(crop.width, 1), max_h / max(crop.height, 1))
    nw, nh = max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))
    fg_resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    px = (CARD_W - nw) // 2
    py = (view_h - nh) // 2

    # Crisp sky-white silhouette rim halo so dark carbon aircraft pop effortlessly off the dark backdrop
    fg_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    fg_layer.paste(fg_resized, (px, py))
    a_chan = fg_layer.getchannel("A")
    halo_a = a_chan.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.6))
    halo_np = np.asarray(halo_a, dtype=np.float32)
    core_np = np.asarray(a_chan, dtype=np.float32)
    rim_alpha = np.clip((halo_np - 0.65 * core_np) * 0.85, 0.0, 180.0).astype(np.uint8)
    rim_rgba = np.zeros((CARD_H, CARD_W, 4), dtype=np.uint8)
    rim_rgba[:, :, 0], rim_rgba[:, :, 1], rim_rgba[:, :, 2] = 195, 224, 255
    rim_rgba[:, :, 3] = rim_alpha
    card = Image.alpha_composite(card, Image.fromarray(rim_rgba, mode="RGBA"))
    card = Image.alpha_composite(card, fg_layer)

    # Bottom high-contrast caption banner + subtle border
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, view_h, CARD_W, CARD_H], fill=(11, 17, 27, 245))
    draw.line([0, view_h, CARD_W, view_h], fill=(64, 118, 176, 220), width=1)
    draw.rectangle([0, 0, CARD_W - 1, CARD_H - 1], outline=(78, 128, 184, 230), width=1)

    font_title = _load_font(12, bold=True)
    font_badge = _load_font(11, bold=False)
    short_title = title.split("(")[0].strip()
    draw.text((10, view_h + 9), short_title, fill=(242, 247, 255, 255), font=font_title)
    if badge:
        bbox = draw.textbbox((0, 0), badge, font=font_badge)
        bw = bbox[2] - bbox[0]
        draw.text((CARD_W - bw - 10, view_h + 10), badge, fill=(125, 211, 252, 255), font=font_badge)

    return card.convert("RGB")


def render_all(out_dir: Path = OUT_DIR, timeout_s: float = 45.0) -> Dict[str, Path]:
    """Launch headless Gazebo once, capture one PBR frame per target, save high-contrast preview PNGs."""
    if "/usr/lib/python3/dist-packages" not in sys.path:
        sys.path.append("/usr/lib/python3/dist-packages")
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.transport13 import Node as GzNode

    out_dir.mkdir(parents=True, exist_ok=True)
    part = f"preview_studio_{os.getpid()}"
    os.environ["GZ_PARTITION"] = part

    captured: Dict[str, np.ndarray] = {}
    lock = threading.Lock()
    node = GzNode()

    def make_cb(key: str):
        def _cb(msg) -> None:
            with lock:
                if key in captured:
                    return
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                if arr.size == msg.width * msg.height * 3:
                    captured[key] = arr.reshape((msg.height, msg.width, 3)).copy()
        return _cb

    for key in TARGETS:
        node.subscribe(GzImage, f"/preview/{key}", make_cb(key))

    with tempfile.TemporaryDirectory(prefix="drone_chase_preview_") as td:
        world_path = Path(td) / "preview_studio.sdf"
        world_path.write_text(_studio_world_sdf())
        env = dict(os.environ, GZ_PARTITION=part)
        # Ensure repo models & ardupilot_gazebo models are on GZ_SIM_RESOURCE_PATH
        res_parts = [str(ROOT / "sim" / "gazebo" / "models")]
        ap_gz = Path(os.environ.get("ARDUPILOT_GZ_HOME", Path.home() / "ardupilot_gazebo")) / "models"
        if ap_gz.exists():
            res_parts.append(str(ap_gz))
        if env.get("GZ_SIM_RESOURCE_PATH"):
            res_parts.append(env["GZ_SIM_RESOURCE_PATH"])
        env["GZ_SIM_RESOURCE_PATH"] = ":".join(res_parts)

        proc = subprocess.Popen(
            ["gz", "sim", "-s", "--headless-rendering", "-r", "-v1", str(world_path)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < timeout_s:
                with lock:
                    n_done = len(captured)
                if n_done >= len(TARGETS):
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.15)
        finally:
            proc.terminate()
            try:
                out_txt, _ = proc.communicate(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                out_txt, _ = proc.communicate()

    missing = [k for k in TARGETS if k not in captured]
    if missing:
        raise RuntimeError(f"Missing preview captures for {missing}. Gazebo output:\n{out_txt[-1200:]}")

    written: Dict[str, Path] = {}
    for key, (_model_dir, label) in TARGETS.items():
        badge = PREVIEW_SPECS.get(key, (0, 0, 0, 0, ""))[4]
        card = _compose_high_contrast_card(captured[key], label, badge)
        dst = out_dir / f"{key}.png"
        card.save(dst, format="PNG", optimize=True)
        arr = np.asarray(card, dtype=np.float32)
        std_val = float(arr[: CARD_H - BANNER_H].std())
        print(f"[ok] {dst.name:16s}  size={card.size[0]}x{card.size[1]}  bytes={dst.stat().st_size:6d}  contrast_std={std_val:.1f}")
        written[key] = dst
    return written


if __name__ == "__main__":
    render_all()
