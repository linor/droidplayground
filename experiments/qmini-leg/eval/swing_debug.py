"""Stage-7 env, zero command, 4 envs, no randomization: per step the reward's view of each foot
(captured stance heights, heel height above them, reference heights, swing target) vs the true heel height."""
import sys, os, argparse
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import quat_apply
import droidplayground.tasks  # noqa
T = os.environ.get("TASK", "DroidPlayground-QMini-Walk-Stage7")
@hydra_task_config(T, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 4; env_cfg.command_zero_prob = 1.0
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_shape_spread = 0.0
    env = gym.make(T, cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    li = r.body_names.index(u.cfg.left_foot_body_name); ri = r.body_names.index(u.cfg.right_foot_body_name)
    def heel(bi, off): return (r.data.body_pos_w[:, bi, :] + quat_apply(r.data.body_quat_w[:, bi, :], off))[:, 2]
    obs, _ = env.reset()
    with torch.inference_mode():
        for k in range(260):
            obs, *_ = env.step(pol(obs["policy"]))
            if k in (20, 24, 26, 30) or (k >= 150 and k % 6 == 0 and k < 240):
                hl = float(heel(li, u._left_heel_local_offset)[0]); hr = float(heel(ri, u._right_heel_local_offset)[0])
                ref = u.foot_height_motion.sample(u.motion_time)[0]
                print(f"[DBG] k {k:3d} ph {float(u.motion_time[0]):.2f}  heel z L {hl*1000:6.1f} R {hr*1000:6.1f} mm | captured L {float(u._left_foot_stance_height[0])*1000:6.1f} R {float(u._right_foot_stance_height[0])*1000:6.1f} "
                      f"| ref h L {float(ref[0])*1000:5.1f} R {float(ref[2])*1000:5.1f} | ratio L {float(u._swing_lift_ema[0,0]/u._swing_ref_ema[0,0].clamp(min=1e-4)):.2f} R {float(u._swing_lift_ema[0,1]/u._swing_ref_ema[0,1].clamp(min=1e-4)):.2f}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
