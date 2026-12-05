"""Sim: validate the hardware FK foot-tilt formula against the true foot orientation, and give the
sim's phase-binned stance-foot sideways tilt at zero command (deterministic policy, --friction, default 0.3)."""
import argparse, sys, os, math
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--k", type=float, default=None); parser.add_argument("--zeta", type=float, default=None)
parser.add_argument("--friction", type=float, default=0.3)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, numpy as np
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import matrix_from_quat
import droidplayground.tasks  # noqa
QL = os.path.join(os.getcwd(), "eval/real_gait.py")
G = {"__file__": QL, "__name__": "x"}; exec(open(QL).read().split("def analyse")[0], G)
FK, rod, JN = G["FK"], G["rod"], G["JN"]
def foot_R(leg, ang):
    R = np.eye(3)
    for st in FK['legs'][leg]['chain']:
        R = R @ rod(st['axis'], st['sign'] * math.radians(ang[st['joint']]))
    return R
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 16; env_cfg.episode_length_s = 16.0; env_cfg.seed = 7
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0
    if args.k is not None: env_cfg.foot_contact_stiffness = args.k
    if args.zeta is not None: env_cfg.foot_contact_damping_ratio = args.zeta
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    from isaaclab.utils.math import quat_apply
    def env_roll(li):    # the env's own stance_foot_roll measure (if this task has it)
        bi = feet[li]; q = r.data.body_quat_w[:, bi, :]; p = r.data.body_pos_w[:, bi, :]
        side = ("left", "right")[li]
        heel = p + quat_apply(q, getattr(u, f"_{side}_heel_local_offset")); toe = p + quat_apply(q, getattr(u, f"_{side}_toe_local_offset"))
        up = quat_apply(q, u._foot_up_local[li]); a = toe - heel
        ac = torch.stack((-a[:, 1], a[:, 0], torch.zeros_like(a[:, 0])), -1); ac = ac / ac.norm(dim=-1, keepdim=True)
        return torch.rad2deg(torch.asin((up * ac).sum(-1).clamp(-1, 1))), torch.minimum(heel[:, 2], toe[:, 2])
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    names = list(r.joint_names); feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    idx = {leg: {j: [i for i, n in enumerate(names) if f"{leg}_{j}" in n][0] for j in JN} for leg in ("left", "right")}
    obs, _ = env.reset(); rec = []; R0 = {}
    with torch.inference_mode():
        for k in range(int(14.0 / u.step_dt)):
            u._cmd_target[:] = 0.0; u._cmd_steps_left[:] = 10_000
            obs, *_ = env.step(pol(obs["policy"]).clamp(-3, 3))
            if k * u.step_dt < 4.0: continue
            q = torch.rad2deg(r.data.joint_pos).cpu().numpy(); g = r.data.projected_gravity_b.cpu().numpy()
            Rb = matrix_from_quat(r.data.root_quat_w).cpu().numpy(); Rf = matrix_from_quat(r.data.body_quat_w[:, feet, :]).cpu().numpy()
            ph = torch.remainder(u.motion_time, 1.0).cpu().numpy()
            has_env = hasattr(u, "_foot_up_local")
            if has_env:
                (erl, hl), (err, hr) = env_roll(0), env_roll(1)
                erl, err, dh = erl.cpu().numpy(), err.cpu().numpy(), (100 * (hl - hr)).cpu().numpy()
            for e in range(u.num_envs):
                up = -g[e] / np.linalg.norm(g[e]); row = [ph[e], math.degrees(math.asin(np.clip(g[e, 0], -1, 1)))]
                for li, leg in enumerate(("left", "right")):
                    Rk = foot_R(leg, {j: float(q[e, idx[leg][j]]) for j in JN})
                    fk_tilt = math.degrees(math.asin(np.clip((Rk @ np.array([1.0, 0, 0])) @ up, -1, 1)))
                    rel = Rb[e].T @ Rf[e, li]                      # true foot orientation in the base frame
                    if leg not in R0: R0[leg] = rel.T @ Rk          # foot-frame offset (constant if the FK is right)
                    true_lat = Rb[e] @ (rel @ R0[leg] @ np.array([1.0, 0, 0]))   # FK lateral axis through the TRUE chain, world
                    row += [fk_tilt, math.degrees(math.asin(np.clip(true_lat[2], -1, 1)))]
                row += [erl[e], err[e], dh[e]] if has_env else [0, 0, 0]
                rec.append(row)
    d = np.array(rec); b = np.minimum((d[:, 0] * 20).astype(int), 19)
    print(f"[TILT] FK vs true foot tilt: mean |diff| L {np.abs(d[:,2]-d[:,3]).mean():.2f} R {np.abs(d[:,4]-d[:,5]).mean():.2f} deg", flush=True)
    print(f"[TILT] k {args.k} zeta {args.zeta}", flush=True)
    print("[TILT] phase  roll | L fk/true/env | R fk/true/env | L-above-R cm", flush=True)
    for k in range(20):
        x = d[b == k].mean(0)
        print(f"[TILT]  {k/20:.2f} {x[1]:+5.1f} | {x[2]:+5.1f}/{x[3]:+5.1f}/{x[6]:+5.1f} | {x[4]:+5.1f}/{x[5]:+5.1f}/{x[7]:+5.1f} | {x[8]:+5.1f}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
