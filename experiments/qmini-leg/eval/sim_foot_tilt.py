"""Sim: validate the hardware FK foot-tilt formula against the true foot orientation, and give the
sim's phase-binned stance-foot sideways tilt at zero command (deterministic policy, friction 0.3)."""
import argparse, sys, os, math
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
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
    env_cfg.friction_randomization_range = (0.3, 0.3); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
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
            for e in range(u.num_envs):
                up = -g[e] / np.linalg.norm(g[e]); row = [ph[e], math.degrees(math.asin(np.clip(g[e, 0], -1, 1)))]
                for li, leg in enumerate(("left", "right")):
                    Rk = foot_R(leg, {j: float(q[e, idx[leg][j]]) for j in JN})
                    fk_tilt = math.degrees(math.asin(np.clip((Rk @ np.array([1.0, 0, 0])) @ up, -1, 1)))
                    rel = Rb[e].T @ Rf[e, li]                      # true foot orientation in the base frame
                    if leg not in R0: R0[leg] = rel.T @ Rk          # foot-frame offset (constant if the FK is right)
                    true_lat = Rb[e] @ (rel @ R0[leg] @ np.array([1.0, 0, 0]))   # FK lateral axis through the TRUE chain, world
                    row += [fk_tilt, math.degrees(math.asin(np.clip(true_lat[2], -1, 1)))]
                rec.append(row)
    d = np.array(rec); b = np.minimum((d[:, 0] * 20).astype(int), 19)
    print(f"[TILT] FK vs true foot tilt: mean |diff| L {np.abs(d[:,2]-d[:,3]).mean():.2f} R {np.abs(d[:,4]-d[:,5]).mean():.2f} deg", flush=True)
    print("[TILT] phase  roll | L fk/true | R fk/true", flush=True)
    for k in range(20):
        x = d[b == k].mean(0)
        print(f"[TILT]  {k/20:.2f} {x[1]:+5.1f} | {x[2]:+5.1f}/{x[3]:+5.1f} | {x[4]:+5.1f}/{x[5]:+5.1f}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
