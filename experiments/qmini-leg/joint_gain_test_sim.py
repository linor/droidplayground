#!/usr/bin/env python3
"""Sim counterpart of joint_gain_test.py: the same plan and target schedule on
the QMini hanging in the air (base held by a stiff spring-damper with its weight compensated, legs free, gravity on), in Isaac
Lab, with every kp/kd combination of every group in parallel (one env each).

On top of the plan's grid it sweeps how the sim models the joint: a stiffness
scale and a damping scale on the commanded kp/kd (sim kp = scale * robot kp,
like the training's actuator_stiffness_scale) and the target delay in control
ticks. analyze_joint_gain_test.py then finds, per joint and per kp/kd, the sim
setting that responds like the robot -- the per-joint sim fit for training at
the new gains.

    ./isaaclab.sh -p experiments/qmini-leg/joint_gain_test_sim.py --headless
    ... --stiffness-scales 0.3,0.45,0.6,0.8,1.0 --damping-scales 1.0 --delays 1,2 --groups ankle,knee

Joints not under test hold the test pose at the robot config's gains, scaled
the same way. The state is recorded at the START of every tick, before that
tick's target has acted -- the same instant a robot send returns its reading.
Writes <out>.npz (the plan, the per-env settings and the per-tick target /
actual / velocity / torque of the two tested joints).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_test_plan as P  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--plan", default=None)
parser.add_argument("--groups", default=None)
parser.add_argument("--config", default=str(HERE / "robot_config_qmini_walk.json"),
                    help="robot config whose gains the joints not under test use")
parser.add_argument("--task", default="DroidPlayground-QMini-Walk-Stage12",
                    help="env task for the robot asset, soles, sim dt/decimation (its own gain scales are NOT used)")
parser.add_argument("--stiffness-scales", default="0.3,0.45,0.6,0.8,1.0")
parser.add_argument("--damping-scales", default="1.0")
parser.add_argument("--delays", default="1,2", help="target delay in control ticks (training uses 1-2)")
parser.add_argument("--frictions", default="0",
                    help="PhysX joint friction coefficients to sweep (static = dynamic, every joint); unitless, the "
                         "resisting torque scales with the load the joint transmits")
parser.add_argument("--viscous", default="0", help="PhysX joint viscous friction coefficients to sweep (every joint)")
parser.add_argument("--roll-armatures", default="",
                    help="hip roll armature values to sweep (default: the asset's); its extra 3x gear stage "
                         "would make the reflected rotor inertia ~9x the other joints'")
parser.add_argument("--dt-div", type=int, default=1,
                    help="physics dt / N (decimation x N); 1 = the training dt. High kd goes numerically unstable at the training dt")
parser.add_argument("--hang-height", type=float, default=0.9, help="base height (m); feet ~0.45 m above the ground")
parser.add_argument("--out", default=None, help="default: logs/joint_gain_test_sim_<timestamp>.npz")
from isaaclab.app import AppLauncher  # noqa: E402
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import droidplayground.tasks  # noqa: E402,F401

plan = P.load_plan(args.plan)
groups = list(plan["groups"]) if not args.groups else [g.strip() for g in args.groups.split(",")]
floats = lambda s: [float(v) for v in s.split(",") if v.strip()]
sscales, dscales, delays = floats(args.stiffness_scales), floats(args.damping_scales), [int(v) for v in floats(args.delays)]
frictions, roll_arms, viscs = floats(args.frictions), (floats(args.roll_armatures) or [None]), floats(args.viscous)
config_gains = {j["name"]: (float(j["kp"]), float(j["kd"])) for j in json.loads(Path(args.config).read_text())["joints"]}

# one env per (group, kp, kd, stiffness scale, damping scale, delay, joint friction, hip roll armature, viscous)
ENVS = [(g, kp, kd, ss, ds, dl, fr, ra, vc) for g in groups for kp, kd in P.combos(plan["groups"][g])
        for ss in sscales for ds in dscales for dl in delays for fr in frictions for ra in roll_arms for vc in viscs]
SCHED = {g: P.schedule(plan, plan["groups"][g]) for g in groups}
T = max(len(s) for s in SCHED.values())


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = len(ENVS)
    if args.dt_div > 1:
        env_cfg.sim.dt /= args.dt_div
        env_cfg.decimation *= args.dt_div
        env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.startup_joint_pos_noise_deg = {k: 0.0 for k in env_cfg.startup_joint_pos_noise_deg}
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.gain_randomization_range = {"stiffness": (1.0, 1.0), "damping": (1.0, 1.0), "armature": (1.0, 1.0)}
    env_cfg.actuator_stiffness_scale = None
    env_cfg.base_mass_randomization_range = (1.0, 1.0)
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    r = u.robot
    dev = u.device
    N = len(ENVS)
    env.reset()

    names = list(r.joint_names)
    idx = {n: names.index(n) for n in names}
    pose = P.test_pose(plan)
    sim_pose = r.data.default_joint_pos[:1].clone().repeat(N, 1)        # extra (passive) joints keep their default
    for n in names:
        dn = _deploy_name(n)
        if dn in pose:
            sim_pose[:, idx[n]] = float(np.radians(pose[dn]))

    # gains: every joint at its config gain x the env's scales, the tested pair at the env's kp/kd x scales
    for act in r.actuators.values():
        for c, jn in enumerate(act.joint_names):
            dn = _deploy_name(jn)
            kp0, kd0 = config_gains[dn]
            kp = torch.full((N,), kp0, device=dev)
            kd = torch.full((N,), kd0, device=dev)
            for e, (g, gkp, gkd, ss, ds, dl, fr, ra, vc) in enumerate(ENVS):
                if dn.endswith(plan["groups"][g]["joint"]):
                    kp[e], kd[e] = gkp, gkd
                kp[e] *= ss
                kd[e] *= ds
            act.stiffness[:, c] = kp
            act.damping[:, c] = kd

    nj = r.num_joints
    fr_t = torch.tensor([e[6] for e in ENVS], device=dev)[:, None].repeat(1, nj)
    r.write_joint_friction_coefficient_to_sim(fr_t, joint_dynamic_friction_coeff=fr_t,
                                              joint_viscous_friction_coeff=torch.tensor([e[8] for e in ENVS], device=dev)[:, None].repeat(1, nj))
    if roll_arms != [None]:
        roll_ids = [idx[n] for n in names if n.endswith("_roll")]
        arm = r.data.joint_armature.clone()
        for e, ent in enumerate(ENVS):
            arm[e, roll_ids] = ent[7]
        r.write_joint_armature_to_sim(arm)

    root = r.data.default_root_state.clone()
    root[:, :3] = u.scene.env_origins
    root[:, 2] += args.hang_height
    root[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
    root[:, 7:] = 0.0
    r.write_root_pose_to_sim(root[:, :7])
    r.write_root_velocity_to_sim(root[:, 7:])
    r.write_joint_state_to_sim(sim_pose, torch.zeros_like(sim_pose))

    dec = u.cfg.decimation
    pdt = u.physics_dt

    # The asset can't take a fixed root joint (the articulation root has no rigid
    # body), and writing the base pose back every substep freezes the joints
    # (gravity stopped acting on the legs). So the base hangs on a stiff
    # spring-damper with the whole robot's weight compensated: base motion stays
    # well under a millimetre, the legs see normal dynamics.
    base = r.body_names.index("base_link") if "base_link" in r.body_names else 0
    weight = r.root_physx_view.get_masses().sum(dim=1).to(dev) * 9.81             # (N,)
    K, C = 5.0e4, 1.5e3                                                            # N/m, N s/m
    KR, CR = 1500.0, 25.0                                                          # N m/rad, N m s/rad
    p0, q0 = root[:, :3].clone(), root[:, 3:7].clone()

    def hold_base():
        p, q = r.data.root_pos_w, r.data.root_quat_w
        f = K * (p0 - p) - C * r.data.root_lin_vel_w
        f[:, 2] += weight
        # rotation error q0 * q^-1 as a rotation vector (small angles)
        qc = q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=dev)
        w0, v0 = q0[:, :1], q0[:, 1:]
        w1, v1 = qc[:, :1], qc[:, 1:]
        e_w = w0 * w1 - (v0 * v1).sum(dim=1, keepdim=True)
        e_v = w0 * v1 + w1 * v0 + torch.cross(v0, v1, dim=1)
        rotvec = 2.0 * e_v * torch.sign(e_w)
        tq = KR * rotvec - CR * r.data.root_ang_vel_w
        r.set_external_force_and_torque(f[:, None, :], tq[:, None, :], body_ids=[base], is_global=True)

    def control_tick(target):
        r.set_joint_position_target(target)
        for _ in range(dec):
            hold_base()
            r.write_data_to_sim()
            u.sim.step(render=False)
            r.update(pdt)

    # settle at the test pose (gravity on the hanging legs), then the schedule
    for _ in range(int(round(1.0 / plan["control_dt"]))):
        control_tick(sim_pose)

    tested = torch.tensor([[idx[P.sim_joint_name(s, plan["groups"][g]["joint"])] for s in P.SIDES]
                           for (g, *_rest) in ENVS], device=dev)            # (N, 2)
    mirror = torch.tensor([P.MIRROR[s] for s in P.SIDES], device=dev)
    delta = torch.zeros(T, N, device=dev)                                    # left-side delta per tick (deg)
    for e, (g, *_rest) in enumerate(ENVS):
        d = torch.tensor([t[5] for t in SCHED[g]], device=dev)
        delta[: len(d), e] = d
    delay = torch.tensor([e[5] for e in ENVS], device=dev)
    rows = torch.arange(N, device=dev)
    rec = {k: torch.zeros(T, N, 2, device=dev) for k in ("target", "actual", "vel", "tau")}
    hist = [sim_pose.clone() for _ in range(max(delays) + 1)]                # targets of the last ticks
    t_wall = time.time()
    base_dev, base_rot = torch.zeros((), device=dev), torch.zeros((), device=dev)
    for k in range(T):
        tgt = sim_pose.clone()
        tgt[rows[:, None], tested] = sim_pose[rows[:, None], tested] + torch.deg2rad(delta[k])[:, None] * mirror
        hist = [tgt] + hist[:-1]
        applied = torch.stack(hist)[delay, rows]                             # each env's delayed target
        # state at the start of the tick (what a robot send returns), before this tick's target acts
        rec["target"][k] = torch.rad2deg(tgt[rows[:, None], tested])
        rec["actual"][k] = torch.rad2deg(r.data.joint_pos[rows[:, None], tested])
        rec["vel"][k] = torch.rad2deg(r.data.joint_vel[rows[:, None], tested])
        rec["tau"][k] = r.data.applied_torque[rows[:, None], tested]
        control_tick(applied)
        base_dev = max(base_dev, (r.data.root_pos_w - p0).norm(dim=1).max())
        base_rot = max(base_rot, torch.rad2deg(2 * torch.acos((r.data.root_quat_w * q0).sum(dim=1).abs().clamp(max=1.0))).max())
    print(f"[JGT-SIM] {N} envs x {T} ticks in {time.time() - t_wall:.0f} s; base moved at most "
          f"{1000 * float(base_dev):.2f} mm / {float(base_rot):.3f} deg")

    out = Path(args.out) if args.out else HERE / "logs" / f"joint_gain_test_sim_{time.strftime('%Y%m%d_%H%M%S')}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, plan=json.dumps(plan), task=args.task, config=args.config, physics_dt=pdt, dt_div=args.dt_div,
        group=np.array([e[0] for e in ENVS]), kp=np.array([e[1] for e in ENVS]), kd=np.array([e[2] for e in ENVS]),
        stiffness_scale=np.array([e[3] for e in ENVS]), damping_scale=np.array([e[4] for e in ENVS]),
        delay=np.array([e[5] for e in ENVS]), friction=np.array([e[6] for e in ENVS]),
        roll_armature=np.array([np.nan if e[7] is None else e[7] for e in ENVS]), viscous=np.array([e[8] for e in ENVS]), n_ticks=np.array([len(SCHED[e[0]]) for e in ENVS]),
        **{k: v.cpu().numpy() for k, v in rec.items()})
    print(f"[JGT-SIM] wrote {out}")
    sys.stdout.flush()
    os._exit(0)


def _deploy_name(sim_name: str) -> str:
    """Revolute_left_pitch -> left_hip_pitch."""
    parts = sim_name.removeprefix("Revolute_").split("_", 1)
    inv = {v: k for k, v in P.SHORT.items()}
    if len(parts) != 2 or parts[0] not in P.SIDES or parts[1] not in inv:
        return sim_name
    return P.joint_name(parts[0], inv[parts[1]])


if __name__ == "__main__":
    run()
