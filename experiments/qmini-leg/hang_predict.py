#!/usr/bin/env python3
"""Sim side of hang_test.py: the model's hanging angles, and the real CoM offset.

A body hanging freely from one point settles with its centre of mass straight
below that point, so no dynamics are needed: for each hang_test.py leg pose,
the model's whole-body CoM in the base frame (from the USD masses and the
pose) gives the gravity direction in the body, (CoM - H) / |CoM - H|, hence
the pitch / roll the IMU should read (asin of its y / x, + = back / left).
H = the carabiner's contact point in the top handle's ring (top inner edge of
the ring, base frame, from Top_Handle_1.stl: x 0, y +0.158 (rear), z +0.088).

  1) model CoMs (Isaac; once per USD/model change):
     isaaclab.sh -p hang_predict.py --compute --out hang_model.json --headless
  2) compare with a robot run (plain python):
     python3 hang_predict.py --model hang_model.json --robot logs/hang_test_<ts>_summary.json

The fit: the real CoM = model CoM (per pose) + a constant offset d (base
frame), least squares on the measured pitch and roll of all poses. A
constant IMU pitch error looks exactly like a fore-aft offset d_y / (H_z -
CoM_z) -- the level readings on the top (top plate 2.84 deg tilted back
against the base frame) give the body pitch without the IMU and break that
tie when present.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import floor_probe_plan as FP  # noqa: E402
from hang_test import POSES, pose_targets  # noqa: E402

H = np.array([0.0, 0.158, 0.088])          # carabiner contact, base frame (m)
TOP_PLATE_PITCH_DEG = 2.841                 # robot top vs base frame, tilted back

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--compute", action="store_true", help="compute the model CoMs in Isaac (needs isaaclab.sh)")
parser.add_argument("--task", default="DroidPlayground-QMini-Walk-Stage25")
parser.add_argument("--usd", default=None)
parser.add_argument("--out", default="hang_model.json")
parser.add_argument("--model", default=None, help="model CoMs JSON from --compute")
parser.add_argument("--robot", default=None, help="hang_test.py _summary.json")
parser.add_argument("--hang", default=None, help="override H as x,y,z (m, base frame)")


def angles(c: np.ndarray, h: np.ndarray) -> tuple[float, float]:
    g = (c - h) / np.linalg.norm(c - h)
    return math.degrees(math.asin(g[1])), math.degrees(math.asin(g[0]))


def compute(args):
    from isaaclab.app import AppLauncher
    p2 = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p2)
    a2, _ = p2.parse_known_args()
    app = AppLauncher(a2).app  # noqa: F841
    import gymnasium as gym
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    import droidplayground.tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    cfg = parse_env_cfg(args.task, num_envs=1)
    cfg.base_mass_randomization_range = (1.0, 1.0)
    if args.usd:
        cfg.robot_cfg.spawn.usd_path = os.path.abspath(args.usd)
    env = gym.make(args.task, cfg=cfg); u = env.unwrapped; r = u.robot
    env.reset()
    names = list(r.joint_names)
    col = [names.index(FP.sim_joint_name(j)) for j in FP.JOINTS]
    rest = FP.rest_pose(FP.Library(FP.DEFAULT_LIBRARY))
    masses = r.root_physx_view.get_masses()[0].to(u.device)
    out = {"task": args.task, "usd": args.usd, "total_mass_kg": float(masses.sum()), "poses": {}}
    root = r.data.default_root_state.clone()
    root[:, :3] += u.scene.env_origins
    root[:, 2] += 1.0                      # in the air
    for p in POSES:
        q = r.data.default_joint_pos.clone()
        for j, c in zip(FP.JOINTS, col):
            q[:, c] = math.radians(pose_targets(rest, p)[j])
        r.write_root_pose_to_sim(root[:, :7]); r.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]))
        r.write_joint_state_to_sim(q, torch.zeros_like(q))
        u.sim.step(render=False); r.update(u.physics_dt)
        com_w = r.data.body_com_pos_w[0]                          # (B, 3)
        c_w = (masses[:, None] * com_w).sum(0) / masses.sum()
        c_b = quat_apply_inverse(r.data.root_quat_w[0:1], (c_w - r.data.root_pos_w[0])[None])[0]
        out["poses"][p] = {"com_base_m": [float(v) for v in c_b],
                           "joint_deg": {j: math.degrees(float(r.data.joint_pos[0, c])) for j, c in zip(FP.JOINTS, col)}}
        print(f"[HANG] {p:7s} model CoM (base frame, m) {np.round(c_b.cpu().numpy(), 4)}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[HANG] wrote {args.out}", flush=True)
    sys.stdout.flush()
    os._exit(0)


def compare(args):
    model = json.loads(Path(args.model).read_text())
    h = np.array([float(v) for v in args.hang.split(",")]) if args.hang else H
    print(f"model: {model['task']}  total mass {model['total_mass_kg']:.2f} kg   hang point H {h}")
    print(f"{'pose':8s} {'model CoM (base, mm)':>26s} {'pred pitch/roll':>16s}", end="")
    rob = json.loads(Path(args.robot).read_text())["poses"] if args.robot else {}
    if rob:
        print(f" | {'IMU pitch/roll':>15s} {'level pitch->body':>18s} {'level roll':>10s}")
    else:
        print()
    rows = []
    for p, m in model["poses"].items():
        c = np.array(m["com_base_m"]); pp, pr = angles(c, h)
        line = f"{p:8s} {np.round(c * 1000, 1)!s:>26s} {pp:+7.2f} {pr:+7.2f}"
        if p in rob:
            r = rob[p]
            # level: top tilt, + = back (hang_test.py from 2026-12-18 stores it with the typed direction)
            lv, lr = r.get("level_top_pitch_back_deg"), r.get("level_roll_left_deg")
            body_lv = None if lv is None else lv - TOP_PLATE_PITCH_DEG
            lv_txt = "-" if body_lv is None else f"{body_lv:+.2f}"
            lr_txt = "-" if lr is None else f"{lr:+.2f}"
            line += f" | {r['pitch_deg']:+7.2f} {r['roll_deg']:+7.2f} {lv_txt:>18s} {lr_txt:>10s}"
            rows.append((c, r["pitch_deg"], r["roll_deg"], body_lv))
        print(line)
    if not rows:
        return
    d_imu = np.zeros(3)
    for src, use_level in (("IMU", False), ("level", True)):
        data = [(c, (lv if use_level else pi), ro) for c, pi, ro, lv in rows if (lv is not None or not use_level)]
        if len(data) < 2:
            continue
        # Gauss-Newton on d (3): residuals = predicted - measured pitch (and roll for the IMU)
        d = d_imu.copy()
        free = [1, 2] if use_level else [0, 1, 2]       # the level has no left-right reading: keep the IMU's x
        for _ in range(30):
            res, J = [], []
            for c, pm, rm in data:
                for k, meas in ((0, pm), (1, rm)):
                    if meas is None or (use_level and k == 1):
                        continue
                    f = lambda dd: angles(c + dd, h)[k]
                    res.append(f(d) - meas)
                    J.append([(f(d + e) - f(d - e)) / 2e-5 for e in np.eye(3)[free] * 1e-5])
            J = np.array(J); res = np.array(res)
            step = np.zeros(3)
            step[free] = np.linalg.lstsq(J, -res, rcond=None)[0]
            d = d + step
            if np.abs(step).max() < 1e-7:
                break
        print(f"\nfit from the {src}: real CoM = model + ({d[0]*1000:+.1f} left, {d[1]*1000:+.1f} rear, "
              f"{d[2]*1000:+.1f} up) mm; rms residual {np.sqrt(np.mean(res**2)):.2f} deg over {len(res)} angles")
        if not use_level:
            d_imu = d.copy()
        print("   (the leg-pose changes alone pin the vertical part; fore-aft and an IMU pitch error trade "
              "off against each other unless the level readings are there)")


if __name__ == "__main__":
    a, _ = parser.parse_known_args()
    if a.compute:
        compute(a)
    else:
        if not a.model:
            raise SystemExit("--model needed (from --compute)")
        compare(a)
