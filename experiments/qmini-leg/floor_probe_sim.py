#!/usr/bin/env python3
"""Sim counterpart of floor_probe_test.py: the same plan and the same per-tick
joint targets (floor_probe_plan.py) on the QMini standing on the ground in
Isaac Lab, no policy. One env per target delay (control ticks); the sim
settings (contact stiffness, floor friction, foot yaw friction, joint
stiffness scale) are per run, so a sweep is several runs.

    ./isaaclab.sh -p experiments/qmini-leg/floor_probe_sim.py --headless
    ... --k 40000 --friction 1.0 --delays 0,1,2 --tests sway_chirp,steps_inplace --out logs/fp_sim_k40k.npz

The state is recorded at the START of every tick (before that tick's target
acts), like a robot send returning its reading. The env's own reset
randomization is turned off (nominal gains, mass, friction, no joint zero
offsets, no IMU bias), but the task's joint friction / soles / dt are kept.
Writes <out>.npz: the plan, the tick labels, per tick and env the targets,
joint angles / velocities / torques, the body's projected gravity, body
angular velocity, yaw angle and position, and each foot's lowest heel/toe
height and yaw.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import floor_probe_plan as FP  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--plan", default=None)
parser.add_argument("--tests", default=None, help="comma-separated test names (default: all)")
parser.add_argument("--task", default="DroidPlayground-QMini-Walk-Stage23")
parser.add_argument("--delays", default="1", help="target delay in control ticks, one env each")
parser.add_argument("--k", type=float, default=None, help="foot contact stiffness N/m (0 = rigid; default: the task's)")
parser.add_argument("--friction", type=float, default=1.0, help="floor friction (static = dynamic)")
parser.add_argument("--yaw-friction", type=float, default=None, help="cfg.foot_yaw_friction_nm (planted-foot yaw torque, N m)")
parser.add_argument("--kp-scale", default="", help="actuator stiffness scale per joint type, e.g. roll=0.8,yaw=0.6")
parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                    help="override any env cfg field (Python literal), e.g. --set foot_contact_damping_ratio=0.1 "
                         "--set \"joint_viscous_friction={'roll': 0.5}\" (a dict updates the cfg's dict)")
parser.add_argument("--zero-offset", default="", metavar="JOINT=DEG,...",
                    help="joint zero calibration error, true angle = encoder angle + DEG (floor_probe_plan joint "
                         "names, e.g. left_ankle=-2.5,right_ankle=2.5): the targets are shifted by it and the "
                         "recorded angles read as the encoder would")
parser.add_argument("--imu-pitch-bias", type=float, default=0.0,
                    help="deg added to the recorded body pitch (IMU mount error), as asin(gravity_y)")
parser.add_argument("--imu-filter", type=float, default=0.02,
                    help="cfg.imu_filter_accel_weight: model the robot IMU's complementary filter in the recorded "
                         "gravity_obs (0 = off, gravity_obs = true gravity); the obs noise and gyro bias are off")
parser.add_argument("--usd", default=None, help="override the robot USD (e.g. other foot collision shapes)")
parser.add_argument("--keep-sole-material", action="store_true",
                    help="skip the per-episode friction randomization, which rewrites every shape's PhysX material "
                         "from (static, dynamic, restitution) only and so drops the sole's compliant DAMPING; the "
                         "feet keep the USD sole material (friction 0.5 x ground 1.0, cfg stiffness AND damping)")
parser.add_argument("--settle-s", type=float, default=2.0, help="standing at the rest pose before the schedule")
parser.add_argument("--out", default=None, help="default: logs/floor_probe_sim_<timestamp>.npz")
from isaaclab.app import AppLauncher  # noqa: E402
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import droidplayground.tasks  # noqa: E402,F401

plan = FP.load_plan(args.plan)
lib = FP.Library(plan.get("library") or FP.DEFAULT_LIBRARY)
TESTS = FP.tests_in(plan, args.tests)
TICKS = FP.schedule(plan, lib, TESTS)
DELAYS = [int(v) for v in args.delays.split(",") if v.strip()]


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    N = len(DELAYS)
    env_cfg.scene.num_envs = N
    env_cfg.startup_joint_pos_noise_deg = {k: 0.0 for k in env_cfg.startup_joint_pos_noise_deg}
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.gain_randomization_range = {"stiffness": (1.0, 1.0), "damping": (1.0, 1.0), "armature": (1.0, 1.0)}
    env_cfg.base_mass_randomization_range = (1.0, 1.0)
    env_cfg.friction_randomization_range = (args.friction, args.friction)
    env_cfg.dynamic_friction_ratio_range = (1.0, 1.0)
    env_cfg.friction_shape_spread = 0.0
    env_cfg.joint_friction_randomization_range = (1.0, 1.0)
    env_cfg.imu_mount_bias_range_deg = 0.0
    env_cfg.startup_support_duration_range_s = (0.0, 0.0)
    env_cfg.imu_gyro_noise_std_deg_s = 0.0
    env_cfg.imu_gravity_noise_std_deg = 0.0
    env_cfg.imu_gyro_bias_range_deg_s = 0.0
    env_cfg.imu_filter_accel_weight = args.imu_filter if args.imu_filter > 0 else None
    if args.k is not None:
        env_cfg.foot_contact_stiffness = None if args.k == 0 else args.k
    if args.yaw_friction is not None:
        env_cfg.foot_yaw_friction_nm = args.yaw_friction
    if args.kp_scale:
        env_cfg.actuator_stiffness_scale = {k: float(v) for k, v in (x.split("=") for x in args.kp_scale.split(","))}
    for kv in args.set:
        key, val = kv.split("=", 1)
        val = ast.literal_eval(val)
        old = getattr(env_cfg, key)                     # AttributeError = typo in the field name
        if isinstance(val, dict) and isinstance(old, dict):
            val = {**old, **val}
        setattr(env_cfg, key, val)
        print(f"[FP-SIM] cfg.{key} = {val!r} (was {old!r})", flush=True)
    if args.usd:
        env_cfg.robot_cfg.spawn.usd_path = os.path.abspath(args.usd)
        print(f"[FP-SIM] robot USD override: {env_cfg.robot_cfg.spawn.usd_path}", flush=True)
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    if args.keep_sole_material:
        u._randomize_friction = lambda env_ids: None
        print("[FP-SIM] friction randomization skipped: USD sole material (incl. damping) kept", flush=True)
    r = u.robot
    dev = u.device
    env.reset()

    names = list(r.joint_names)
    col = [names.index(FP.sim_joint_name(j)) for j in FP.JOINTS]       # FP.JOINTS order -> sim joint index
    rest = FP.rest_pose(lib)
    zoff = {k: float(v) for k, v in (x.split("=") for x in args.zero_offset.split(",") if x.strip())}
    assert set(zoff) <= set(FP.JOINTS), f"unknown joints in --zero-offset: {set(zoff) - set(FP.JOINTS)}"
    off = torch.zeros(len(names), device=dev)                    # true - encoder (rad), per sim joint
    for j, c in zip(FP.JOINTS, col):
        off[c] = math.radians(zoff.get(j, 0.0))
    q_rest = r.data.default_joint_pos.clone()
    for j, c in zip(FP.JOINTS, col):
        q_rest[:, c] = math.radians(rest[j])
    q_rest = q_rest + off                                        # the TRUE rest pose (encoder reads rest)
    cb = math.cos(math.radians(args.imu_pitch_bias))
    sb = math.sin(math.radians(args.imu_pitch_bias))

    root = r.data.default_root_state.clone()
    root[:, :3] += u.scene.env_origins

    def place():
        """Robot back at the rest pose, standing (also after a fall)."""
        r.write_root_pose_to_sim(root[:, :7])
        r.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:]))
        r.write_joint_state_to_sim(q_rest, torch.zeros_like(q_rest))

    dec, pdt = u.cfg.decimation, u.physics_dt
    yaw_fric = u.cfg.foot_yaw_friction_nm is not None

    def control_tick(target):
        r.set_joint_position_target(target)
        for _ in range(dec):
            if yaw_fric:
                u._apply_foot_yaw_friction()
            r.write_data_to_sim()
            u.sim.step(render=False)
            r.update(pdt)

    def settle():
        place()
        for _ in range(int(round(args.settle_s / plan["control_dt"]))):
            control_tick(q_rest)

    feet = [(u._left_foot_body_idx, u._left_heel_local_offset, u._left_toe_local_offset),
            (u._right_foot_body_idx, u._right_heel_local_offset, u._right_toe_local_offset)]
    ground = u.scene.env_origins[:, 2]

    def yaw_of(q):                                   # (N, 4) wxyz -> yaw (rad)
        w, x, y, z = q.unbind(-1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    T = len(TICKS)
    tgt_all = torch.tensor([[math.radians(t[4][j]) for j in FP.JOINTS] for t in TICKS], device=dev)   # (T, 10)
    rec = {k: torch.zeros(T, N, 10, device=dev) for k in ("target", "actual", "vel", "tau")}
    rec.update({k: torch.zeros(T, N, 3, device=dev) for k in ("gravity_b", "gravity_obs", "ang_vel_b", "pos_w")})
    rec["yaw"] = torch.zeros(T, N, device=dev)
    rec["foot_z"] = torch.zeros(T, N, 2, device=dev)
    rec["foot_yaw"] = torch.zeros(T, N, 2, device=dev)
    delay = torch.tensor(DELAYS, device=dev)
    rows = torch.arange(N, device=dev)
    colt = torch.tensor(col, device=dev)
    hist = [q_rest.clone() for _ in range(max(DELAYS) + 1)]
    t_wall = time.time()
    for k in range(T):
        if k == 0 or TICKS[k][0] != TICKS[k - 1][0]:      # every test starts standing at the rest pose
            settle()
            hist = [q_rest.clone() for _ in range(max(DELAYS) + 1)]
        tgt = q_rest.clone()
        tgt[:, colt] = tgt_all[k] + off[colt]
        hist = [tgt] + hist[:-1]
        applied = torch.stack(hist)[delay, rows]
        rec["target"][k] = torch.rad2deg(tgt[:, colt] - off[colt])
        rec["actual"][k] = torch.rad2deg(r.data.joint_pos[:, colt] - off[colt])
        rec["vel"][k] = torch.rad2deg(r.data.joint_vel[:, colt])
        rec["tau"][k] = r.data.applied_torque[:, colt]
        g = r.data.projected_gravity_b                           # rotated about body x: pitch + bias
        rec["gravity_b"][k] = torch.stack([g[:, 0], cb * g[:, 1] - sb * g[:, 2], sb * g[:, 1] + cb * g[:, 2]], -1)
        rec["ang_vel_b"][k] = r.data.root_ang_vel_b
        # what the policy would observe (the IMU filter, if on), one read per tick
        go = u._get_observations()["policy"][:, 20:23]
        rec["gravity_obs"][k] = torch.stack([go[:, 0], cb * go[:, 1] - sb * go[:, 2], sb * go[:, 1] + cb * go[:, 2]], -1)
        rec["pos_w"][k] = r.data.root_pos_w - u.scene.env_origins
        rec["yaw"][k] = yaw_of(r.data.root_quat_w)
        for i, (bi, heel, toe) in enumerate(feet):
            rec["foot_z"][k, :, i] = u._foot_low_z(bi, heel, toe) - ground
            rec["foot_yaw"][k, :, i] = yaw_of(r.data.body_quat_w[:, bi, :])
        control_tick(applied)
    tilt = torch.rad2deg(torch.asin(rec["gravity_b"][..., :2].norm(dim=-1).clamp(max=1.0)))
    print(f"[FP-SIM] {N} envs x {T} ticks in {time.time() - t_wall:.0f} s; max tilt per env "
          + " ".join(f"d{d}: {float(tilt[:, e].max()):.1f}" for e, d in enumerate(DELAYS)), flush=True)

    out = Path(args.out) if args.out else HERE / "logs" / f"floor_probe_sim_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, plan=json.dumps(plan), tests=np.array(TESTS), task=args.task, delays=np.array(DELAYS),
        settings=json.dumps({"k": u.cfg.foot_contact_stiffness, "friction": args.friction,
                             "yaw_friction": u.cfg.foot_yaw_friction_nm, "kp_scale": args.kp_scale, "set": args.set,
                             "zero_offset": zoff, "imu_pitch_bias": args.imu_pitch_bias,
                             "imu_filter": args.imu_filter, "usd": args.usd,
                             "keep_sole_material": args.keep_sole_material,
                             "physics_dt": pdt, "decimation": dec}),
        joints=np.array(FP.JOINTS), tick_test=np.array([t[0] for t in TICKS]), tick_label=np.array([t[1] for t in TICKS]),
        tick_seg=np.array([t[2] for t in TICKS]), tick_extra=np.array([np.nan if t[3] is None else t[3] for t in TICKS]),
        **{k: v.cpu().numpy() for k, v in rec.items()})
    print(f"[FP-SIM] wrote {out}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    run()
