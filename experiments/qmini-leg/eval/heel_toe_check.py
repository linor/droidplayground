"""Where do the heel/toe reference points of each foot sit in the standing pose? World position relative to the
robot base (x, y) and height above the ground, plus the foot body frames' orientation."""
import sys, os, argparse
parser = argparse.ArgumentParser()
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import quat_apply
import droidplayground.tasks  # noqa
T = "DroidPlayground-QMini-Walk-Stage7"
@hydra_task_config(T, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.startup_joint_pos_noise_deg = {k: 0.0 for k in env_cfg.startup_joint_pos_noise_deg}
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env = gym.make(T, cfg=env_cfg); u = env.unwrapped; r = u.robot
    env.reset()
    nj = u.num_joints
    with torch.inference_mode():
        for _ in range(30):   # hold the stance (residual 0 -> reference; force cmd 0 at phase ~0 by resetting motion time)
            u.motion_time[:] = 0.0
            env.step(torch.zeros(1, u.cfg.action_space, device=u.device))
    root = r.data.root_pos_w[0]
    for side, bn, h, t in (("L", u.cfg.left_foot_body_name, u._left_heel_local_offset, u._left_toe_local_offset),
                           ("R", u.cfg.right_foot_body_name, u._right_heel_local_offset, u._right_toe_local_offset)):
        bi = r.body_names.index(bn); p = r.data.body_pos_w[0, bi]; q = r.data.body_quat_w[0, bi]
        print(f"[HT] {side} foot body {bn}: origin rel. base {[round(float(v), 3) for v in (p - root)]}, quat (w,x,y,z) {[round(float(v), 3) for v in q]}", flush=True)
        for nm, off in (("heel", h), ("toe", t)):
            w = p + quat_apply(q.unsqueeze(0), off[:1] if off.dim() > 1 else off.unsqueeze(0))[0]
            print(f"[HT]   {nm}: world rel. base x {float(w[0]-root[0]):+.3f} y {float(w[1]-root[1]):+.3f}, height above ground {float(w[2]) * 1000:+.1f} mm", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
