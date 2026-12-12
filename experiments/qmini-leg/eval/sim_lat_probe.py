"""Lateral-dynamics probe: one sim config (sole contact stiffness/damping, gain scales, delay) with the
randomization off, zero command (or --cmd), 32 envs, 4-20 s. Prints the hardware-comparable signature:
roll rms, roll spectrum share at 1x/2x/3x gait frequency, phase-binned roll at the weight-shift phases,
per-cycle whole-foot lift (each foot's peak height above the other, lowest heel/toe point), the share of
cycles with one foot < 60 % of the other, and corr(cycle mean roll, L-R lift)."""
import argparse, sys, os, math
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--cmd", default="0,0,0"); parser.add_argument("--friction", type=float, default=0.3); parser.add_argument("--envs", type=int, default=32)
parser.add_argument("--k", type=float, default=None, help="foot contact stiffness N/m, 0 = rigid"); parser.add_argument("--zeta", type=float, default=None)
parser.add_argument("--kp", type=float, default=1.0); parser.add_argument("--kd", type=float, default=1.0); parser.add_argument("--delay", default=None, help="lo,hi steps")
parser.add_argument("--friction-joint", default=None, help="yaw=0.45,roll=..,... PhysX joint friction (cfg.joint_friction)"); parser.add_argument("--viscous-joint", default=None); parser.add_argument("--tag", default=""); parser.add_argument("--imu-bias", default=None, help="x,y,z deg axis-angle IMU mount rotation (base frame; y = roll reading, x = pitch reading)"); parser.add_argument("--com-shift", default=None, help="x,y,z cm: shift the base-link centre of mass (base frame)"); parser.add_argument("--kp-joint", default=None, help="yaw=0.5,roll=0.6,... per joint-type stiffness scale")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, numpy as np
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import quat_apply
import droidplayground.tasks  # noqa
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.envs; env_cfg.episode_length_s = 25.0
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0
    env_cfg.gain_randomization_range = {"stiffness": (args.kp, args.kp), "damping": (args.kd, args.kd), "armature": (1.0, 1.0)}
    env_cfg.base_mass_randomization_range = (1.0, 1.0); env_cfg.imu_mount_bias_range_deg = 0.0
    if args.k is not None: env_cfg.foot_contact_stiffness = None if args.k == 0 else args.k
    if args.zeta is not None: env_cfg.foot_contact_damping_ratio = args.zeta
    kv = lambda t: {k: float(v) for k, v in (x.split("=") for x in t.split(","))}
    if args.friction_joint: env_cfg.joint_friction = kv(args.friction_joint)
    if args.viscous_joint: env_cfg.joint_viscous_friction = kv(args.viscous_joint)
    if args.delay: lo, hi = (int(v) for v in args.delay.split(",")); env_cfg.action_delay_range_steps = {k: (lo, hi) for k in env_cfg.action_delay_range_steps}
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    if args.kp_joint:
        sc = {k: float(v) for k, v in (kv.split("=") for kv in args.kp_joint.split(","))}
        for name, act in r.actuators.items():
            for c, jn in enumerate(act.joint_names):
                for suf, f in sc.items():
                    if jn.endswith(suf): u._default_actuator_gains[name]["stiffness"][:, c] *= f
    if args.com_shift:
        coms = r.root_physx_view.get_coms().clone(); sh = torch.tensor([float(v) / 100 for v in args.com_shift.split(",")])
        coms[:, 0, :3] += sh; r.root_physx_view.set_coms(coms, torch.arange(u.num_envs))
        print(f"[LAT] base COM shifted by {args.com_shift} cm (body {r.body_names[0]})", flush=True)
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([float(v) for v in args.cmd.split(",")], device=u.device).expand(u.num_envs, 3)
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    def low(bi, a, b):
        p, q = r.data.body_pos_w[:, bi, :], r.data.body_quat_w[:, bi, :]
        return torch.minimum((p + quat_apply(q, a))[:, 2], (p + quat_apply(q, b))[:, 2])
    obs, _ = env.reset()
    if args.imu_bias:
        u._imu_mount_bias_axis_angle_rad[:] = torch.deg2rad(torch.tensor([float(v) for v in args.imu_bias.split(",")], device=u.device))
        print(f"[LAT] IMU mount bias {args.imu_bias} deg (axis-angle, base frame)", flush=True)
    rec = []; TE = []; GT = []; GA = []; fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(int(20.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            obs, _, term, _, _ = env.step(pol(obs["policy"]).clamp(-3, 3)); fell |= term
            if k * u.step_dt >= 4.0:
                ph = torch.remainder(u.motion_time / u.motion.length, 1.0)
                d = low(feet[0], u._left_heel_local_offset, u._left_toe_local_offset) - low(feet[1], u._right_heel_local_offset, u._right_toe_local_offset)
                roll = torch.rad2deg(torch.asin(r.data.projected_gravity_b[:, 0].clamp(-1, 1)))
                rec.append(torch.stack((ph, 100 * d, roll, torch.rad2deg(r.data.root_ang_vel_w[:, 2])), 1).cpu())
                GT.append(torch.rad2deg(u._rate_last_targets[:, :u.num_joints]).cpu()); GA.append(torch.rad2deg(r.data.joint_pos[:, :u.num_joints]).cpu())
                TE.append(torch.rad2deg((r.data.joint_pos[:, :u.num_joints] - u._rate_last_targets[:, :u.num_joints]).abs()).mean(0).cpu())
    D = torch.stack(rec).numpy()                      # (T, envs, 3)
    ok = ~fell.cpu().numpy(); D = D[:, ok]; T, E, _ = D.shape; dt = u.step_dt
    roll = D[:, :, 2]; ph = D[:, :, 0]
    # gait frequency from the phase rate
    dph = np.diff(ph, axis=0); fg = np.median(dph[dph > 0]) / dt
    fr = np.fft.rfftfreq(T, dt); P = np.zeros(len(fr))
    for e in range(E):
        x = roll[:, e] - roll[:, e].mean(); P += np.abs(np.fft.rfft(x * np.hanning(T))) ** 2
    band = lambda f0: P[(fr > f0 * 0.85) & (fr < f0 * 1.15)].sum()
    tot = band(fg) + band(2 * fg) + band(3 * fg)
    b = np.minimum((ph * 20).astype(int), 19); prof = [roll[b == k].mean() for k in range(20)]
    # per-cycle lift (per env, cycles split on phase wraps)
    cyc = []
    for e in range(E):
        w = np.flatnonzero(np.diff(ph[:, e]) < -0.5)
        for a, c in zip(w[:-1], w[1:]):
            d = D[a + 1:c + 1, e, 1]; cyc.append((roll[a + 1:c + 1, e].mean(), d.max(), (-d).max()))
    C = np.array(cyc); L, R = C[:, 1], C[:, 2]
    asym = ((L < 0.6 * R) | (R < 0.6 * L)).mean()
    corr = np.corrcoef(C[:, 0], L - R)[0, 1]
    print(f"[LAT] {args.tag:18s} k {u.cfg.foot_contact_stiffness} zeta {u.cfg.foot_contact_damping_ratio} kp {args.kp_joint or args.kp} kd {args.kd} delay {args.delay} cmd {args.cmd}: "
          f"falls {int((~ok).sum())}/{args.envs} | roll rms {np.sqrt(((roll - roll.mean(0)) ** 2).mean()):.1f} mean {roll.mean():+.2f} | spectrum 1x/2x/3x {band(fg)/tot:.0%}/{band(2*fg)/tot:.0%}/{band(3*fg)/tot:.0%} | "
          f"roll@0.10 {prof[2]:+.1f} @0.60 {prof[12]:+.1f} | lift L {np.median(L):.1f} R {np.median(R):.1f} asym cycles {asym:.0%} corr(roll,L-R) {corr:+.2f}")
    te = torch.stack(TE).mean(0); names = [n.removeprefix("Revolute_") for n in r.joint_names[:u.num_joints]]
    wz = D[:, :, 3]
    print(f"[LAT] {args.tag:18s} yaw rate deg/s: mean {wz.mean():+.1f}  rms around each env's mean {np.sqrt(((wz - wz.mean(0)) ** 2).mean()):.1f}")
    GT = torch.stack(GT).numpy()[:, ok]; GA = torch.stack(GA).numpy()[:, ok]; gl = []
    for j, n in enumerate(names):
        tt = (GT[:, :, j] - GT[:, :, j].mean(0)).ravel(); aa = (GA[:, :, j] - GA[:, :, j].mean(0)).ravel()
        gl.append(f"{n}={np.dot(tt, aa) / np.dot(tt, tt):.2f}(tgt {tt.std():.1f})")
    print(f"[LAT] {args.tag:18s} response gain: " + " ".join(gl))
    print(f"[LAT] {args.tag:18s} mean |actual - target| deg: " + "  ".join(f"{n}={float(v):.1f}" for n, v in zip(names, te)))
    sys.stdout.flush(); os._exit(0)
run()
