"""All envs on ONE fixed command (stage-2 task, its rewards): mean of every logged term over the last 6 s."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--library", required=True)
parser.add_argument("--cmd", required=True); parser.add_argument("--out", required=True)
parser.add_argument("--friction", type=float, default=0.3)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, json
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
T = os.environ.get("TASK", "DroidPlayground-QMini-Walk-Stage2")
@hydra_task_config(T, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 64; env_cfg.gait_library_path = args.library
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0)
    env_cfg.episode_length_s = 14.0
    env = gym.make(T, cfg=env_cfg); u = env.unwrapped
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([float(v) for v in args.cmd.split(",")], device=u.device).expand(u.num_envs, 3)
    obs, _ = env.reset(); acc = {}; n = 0
    with torch.inference_mode():
        for k in range(int(12.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            obs, rew, term, trunc, ex = env.step(pol(obs["policy"]).clamp(-3, 3))
            if k * u.step_dt >= 6.0:
                for key, v in ex.get("log", {}).items():
                    acc[key] = acc.get(key, 0.0) + float(v)
                acc["_total_reward"] = acc.get("_total_reward", 0.0) + float(rew.mean()); n += 1
    json.dump({k: v / n for k, v in acc.items()}, open(args.out, "w"), indent=0)
    sys.stdout.flush(); os._exit(0)
run()
