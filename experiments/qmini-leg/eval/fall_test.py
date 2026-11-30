"""Falls under TRAINING conditions: the task's own randomization (friction, joint zero offsets, gains, mass)
and its own command sampling (resampled every few s, ramps), deterministic policy, N envs for --seconds.
Prints falls per env-minute and, per fall, the command and body tilt just before it."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--seconds", type=float, default=60.0); parser.add_argument("--envs", type=int, default=256)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.envs; env_cfg.seed = 7
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    obs, _ = env.reset(); n = int(args.seconds / u.step_dt); falls = 0; info = []
    prev_g = r.data.projected_gravity_b.clone(); prev_cmd = u._cmd.clone()
    with torch.inference_mode():
        for k in range(n):
            obs, _, term, trunc, _ = env.step(pol(obs["policy"]).clamp(-3, 3))
            f = term & ~trunc
            if f.any():
                for i in torch.nonzero(f).flatten().tolist():
                    g = prev_g[i]; c = prev_cmd[i]
                    info.append((float(torch.rad2deg(torch.asin(g[1].clamp(-1, 1)))), float(torch.rad2deg(torch.asin(g[0].clamp(-1, 1)))), [round(float(v), 3) for v in c]))
                falls += int(f.sum())
            prev_g = r.data.projected_gravity_b.clone(); prev_cmd = u._cmd.clone()
    env_min = args.envs * args.seconds / 60.0
    print(f"[FALL] {args.task}: {falls} falls in {env_min:.0f} env-minutes = {falls / env_min:.3f} per env-minute", flush=True)
    for p, ro, c in info[:12]:
        print(f"[FALL]   pitch {p:+6.1f} roll {ro:+6.1f} just before, command {c}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
