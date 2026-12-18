"""Sim: play a hardware CSV's joint targets open-loop (no policy) and compare the body's response.

Every 20 ms row's target_deg_<joint> (sim joint convention, degrees) is sent to the sim robot as its
PD target -- the env's own action pipeline (reference, residual, delay, rate limit) is bypassed.
Randomization is off (nominal gains, mass, joint friction), ground friction --friction. Prints, per
gait phase (from the CSV's phase obs), the robot's and the sim's body roll / pitch and the sim's
L-above-R foot height (lowest heel/toe point). If the sim body tips more/less/earlier than the robot
under the SAME leg motion, the sim's whole-body dynamics differ from the robot's.

  $I -p eval/sim_replay_targets.py --csv CSV --task <task> [--t0 0 --t1 30] [--friction 0.36]
  $I -p eval/sim_replay_targets.py --library LIB.npz [--cmd 0,0,0 --seconds 20] --task <task> ...   (pure reference, no policy)
        [--k 8000 --zeta 0.5] [--kp-scale roll=0.6] [--joint-friction roll=1.5] [--joint-viscous roll=4]
        [--add-mass 1.1 --add-at 0,0,0.1] [--joint-err] [--slip] --headless
[FIT] = zero-command roll phase profile hw vs sim (rmse, corr) and the sim's double-step pops.
"""
import argparse, sys, os, math, csv
parser = argparse.ArgumentParser(); parser.add_argument("--csv", default=None); parser.add_argument("--task", required=True)
parser.add_argument("--library", default=None, help="instead of --csv: play a gait library's reference open loop "
                    "(no policy) at --cmd for --seconds; the 'hw' columns are then 0 (a level body)")
parser.add_argument("--usd", default=None, help="robot USD to spawn instead of the task's (e.g. a feet-moved variant)")
parser.add_argument("--foot-inward-cm", type=float, default=0.0, help="move the env's heel/toe reference points inward "
                    "by this much (match a USD whose feet were moved inward)")
parser.add_argument("--cmd", default="0,0,0"); parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--t0", type=float, default=0.0); parser.add_argument("--t1", type=float, default=1e9)
parser.add_argument("--friction", type=float, default=0.36)
parser.add_argument("--k", type=float, default=None); parser.add_argument("--zeta", type=float, default=None)
parser.add_argument("--envs", type=int, default=4)
parser.add_argument("--keep-sole-material", action="store_true", help="skip the env's friction randomization (it drops the "
                    "sole's compliant DAMPING, see cfg.foot_sole_friction); the feet keep the USD sole material with "
                    "friction --friction and damping --zeta (default the cfg's)")
parser.add_argument("--pitch-hold", type=float, default=0.0, help="virtual rope: body pitch torque gain (N m/rad) "
                    "pulling the sim pitch onto the CSV's pitch; roll stays free. Open loop the sim tips back without it.")
parser.add_argument("--pitch-sign", type=float, default=1.0)
parser.add_argument("--kp-scale", default="", help="actuator stiffness scale per joint type, e.g. roll=0.6,ankle=0.5")
parser.add_argument("--joint-friction", default="", help="override joint (Coulomb) friction per type, e.g. roll=1.5")
parser.add_argument("--joint-viscous", default="", help="override joint viscous friction per type, e.g. roll=4")
parser.add_argument("--add-mass", type=float, default=0.0, help="kg added to the base as a point mass at --add-at")
parser.add_argument("--add-at", default="0,0,0", help="where (m, base frame, relative to the base CoM; +x left, +y rear, +z up)")
parser.add_argument("--torsional", type=float, default=None, help="foot torsional patch radius (m), cfg.foot_torsional_patch_radius")
parser.add_argument("--yaw-friction", type=float, default=None, help="planted-foot yaw friction torque N m, cfg.foot_yaw_friction_nm")
parser.add_argument("--yaw-scale", type=float, default=1.0, help="scale both hip-yaw targets about their window mean (test: real yaw motion less effective, e.g. structural twist after the encoder)")
parser.add_argument("--inertia-scale", type=float, default=1.0, help="scale every body's rotational inertia (mass and CoM unchanged)")
parser.add_argument("--slip", action="store_true", help="also print per-phase sideways sliding of each foot while it is down")
parser.add_argument("--joint-err", action="store_true", help="also print per-phase |actual-target| per joint, hw vs sim")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, numpy as np
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import quat_apply
import droidplayground.tasks  # noqa

HW = ["left_hip_yaw", "right_hip_yaw", "left_hip_roll", "right_hip_roll", "left_hip_pitch", "right_hip_pitch",
      "left_knee", "right_knee", "left_ankle", "right_ankle"]

LIB_NAMES = {"left_yaw": "left_hip_yaw", "left_roll": "left_hip_roll", "left_pitch": "left_hip_pitch",
             "right_yaw": "right_hip_yaw", "right_roll": "right_hip_roll", "right_pitch": "right_hip_pitch"}

def library_rows(path):
    """Synthetic CSV rows from a gait library: trilinear in command, linear in phase, 20 ms steps."""
    z = np.load(path, allow_pickle=True); cmd = [float(v) for v in args.cmd.split(",")]
    axes = [z["vx"], z["vy"], z["wz"]]; idx = []; fr = []
    for v, ax in zip(cmd, axes):
        if len(ax) == 1: idx.append(0); fr.append(0.0); continue
        i = int(np.clip(np.searchsorted(ax, v) - 1, 0, len(ax) - 2)); idx.append(i); fr.append(float(np.clip((v - ax[i]) / (ax[i + 1] - ax[i]), 0, 1)))
    q = 0.0; T = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = [min(idx[0] + dx, len(axes[0]) - 1), min(idx[1] + dy, len(axes[1]) - 1), min(idx[2] + dz, len(axes[2]) - 1)]
                w = (fr[0] if dx else 1 - fr[0]) * (fr[1] if dy else 1 - fr[1]) * (fr[2] if dz else 1 - fr[2])
                q = q + w * z["joint_pos_deg"][tuple(ii)]; T = T + w * float(z["period_s"][tuple(ii)])
    names = [LIB_NAMES.get(j, j) for j in z["joint_order"]]; n = q.shape[0]; rows = []
    for k in range(int(args.seconds / 0.02)):
        ph = (k * 0.02 / T) % 1.0; x = ph * n; i0 = int(x) % n; i1 = (i0 + 1) % n; a = x - int(x)
        d = {"t_wall": k * 0.02, "obs_phase_sin": math.sin(2 * math.pi * ph), "obs_phase_cos": math.cos(2 * math.pi * ph),
             "obs_imu_gravity_x": 0.0, "obs_imu_gravity_y": 0.0,
             "obs_command_vx": cmd[0], "obs_command_vy": cmd[1], "obs_command_wz": cmd[2]}
        for j, nm in enumerate(names):
            d[f"target_deg_{nm}"] = float((1 - a) * q[i0, j] + a * q[i1, j]); d[f"_act_next_{nm}"] = float("nan")
        rows.append(d)
    print(f"[LIB] {os.path.basename(path)} cmd {cmd} period {T:.2f} s, {len(rows)} rows", flush=True)
    return rows

def load_csv(path):
    if args.library: return library_rows(args.library)
    rows = []
    with open(path, errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                d = {k: float(v) for k, v in r.items() if k and v not in (None, "")}
            except ValueError:
                continue
            if all(f"target_deg_{j}" in d for j in HW) and args.t0 <= d["t_wall"] <= args.t1:
                rows.append(d)
    for a, b in zip(rows, rows[1:] + rows[-1:]):   # hw joint error one step aligned: actual(i+1) - target(i)
        for j in HW: a[f"_act_next_{j}"] = b.get(f"actual_deg_{j}", float("nan"))
    return rows

@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    rows = load_csv(args.csv)
    env_cfg.scene.num_envs = args.envs; env_cfg.seed = 7
    env_cfg.episode_length_s = len(rows) * 0.02 + 10.0
    for name, val in (("base_mass_randomization_range", (1.0, 1.0)), ("joint_friction_randomization_range", (1.0, 1.0)),
                      ("friction_randomization_range", (args.friction, args.friction)), ("dynamic_friction_ratio_range", (1.0, 1.0)),
                      ("friction_shape_spread", 0.0), ("push_interval_range_s", (1000.0, 1000.0)),
                      ("startup_support_duration_range_s", (0.0, 0.0))):
        if hasattr(env_cfg, name): setattr(env_cfg, name, val)
    for name, val in (("gain_randomization_range", (1.0, 1.0)), ("joint_zero_offset_range_deg", 0.0),
                      ("startup_joint_pos_noise_deg", 0.0), ("action_delay_range_steps", (0, 0))):
        if isinstance(getattr(env_cfg, name, None), dict): setattr(env_cfg, name, {k: val for k in getattr(env_cfg, name)})
    def kv(txt): return {a.split("=")[0]: float(a.split("=")[1]) for a in txt.split(",") if a}
    if args.kp_scale: env_cfg.actuator_stiffness_scale = {**(env_cfg.actuator_stiffness_scale or {}), **kv(args.kp_scale)}
    if args.joint_friction: env_cfg.joint_friction = {**(env_cfg.joint_friction or {}), **kv(args.joint_friction)}
    if args.joint_viscous: env_cfg.joint_viscous_friction = {**(env_cfg.joint_viscous_friction or {}), **kv(args.joint_viscous)}
    if args.usd: env_cfg.robot_cfg = env_cfg.robot_cfg.replace(spawn=env_cfg.robot_cfg.spawn.replace(usd_path=os.path.abspath(args.usd)))
    if args.foot_inward_cm:
        d = args.foot_inward_cm / 100.0
        for side, sg in (("left", -1.0), ("right", +1.0)):
            for pt in ("heel", "toe"):
                x, y, zz = getattr(env_cfg, f"{side}_{pt}_local_m"); setattr(env_cfg, f"{side}_{pt}_local_m", (x + sg * d, y, zz))
    if args.k is not None: env_cfg.foot_contact_stiffness = None if args.k == 0 else args.k   # 0 = rigid contact
    if args.torsional is not None: env_cfg.foot_torsional_patch_radius = args.torsional
    if args.yaw_friction is not None: env_cfg.foot_yaw_friction_nm = args.yaw_friction
    if args.zeta is not None: env_cfg.foot_contact_damping_ratio = args.zeta
    if args.keep_sole_material: env_cfg.foot_sole_friction = args.friction
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    if args.keep_sole_material:
        u._randomize_friction = lambda env_ids: None
        print(f"[REPLAY] friction randomization skipped: sole material friction {args.friction}, damping ratio {env_cfg.foot_contact_damping_ratio}", flush=True)
    if args.torsional is not None:
        from pxr import PhysxSchema
        import omni.usd
        st = omni.usd.get_context().get_stage(); found = []
        for name in (u.cfg.left_foot_body_name, u.cfg.right_foot_body_name):
            for prim in st.GetPrimAtPath(f"/World/envs/env_1/Robot/{name}").GetAllChildren() if st.GetPrimAtPath(f"/World/envs/env_1/Robot/{name}") else []:
                for q in [prim] + list(prim.GetAllChildren()):
                    if q.HasAPI(PhysxSchema.PhysxCollisionAPI):
                        found.append((str(q.GetPath()).split("/")[-1], PhysxSchema.PhysxCollisionAPI(q).GetTorsionalPatchRadiusAttr().Get()))
        print(f"[TORS] torsional patch radius on env_1 foot colliders: {found[:4]}", flush=True)
    sim_names = list(r.joint_names)
    col = []
    for j in HW:
        side, rest = j.split("_", 1); short = rest.replace("hip_", "")
        col.append([i for i, n in enumerate(sim_names) if n.endswith(f"{side}_{short}")][0])
    T = torch.tensor([[math.radians(d[f"target_deg_{j}"]) for j in HW] for d in rows], device=u.device)
    if args.yaw_scale != 1.0:
        for i in (0, 1):   # HW[0], HW[1] = left/right hip yaw
            m_ = T[:, i].mean(); T[:, i] = m_ + args.yaw_scale * (T[:, i] - m_)
        print(f"[YAWSCALE] hip yaw targets scaled x{args.yaw_scale} about the window mean", flush=True)
    tgt = r.data.default_joint_pos.clone()
    orig_apply = u._apply_action
    pitch_ref = [0.0]; prev_pitch = [None]; rope_tq = []
    zf = torch.zeros(u.num_envs, 1, 3, device=u.device)
    def apply_action():          # run the env's own bookkeeping, then overwrite the PD targets
        orig_apply(); r.set_joint_position_target(tgt)
        if args.pitch_hold > 0:
            pitch = torch.asin(r.data.projected_gravity_b[:, 1].clamp(-1, 1))
            rate = (pitch - prev_pitch[0]) / u.physics_dt if prev_pitch[0] is not None else torch.zeros_like(pitch)
            prev_pitch[0] = pitch.clone()
            tq = zf.clone(); tq[:, 0, 0] = args.pitch_sign * (-args.pitch_hold * (pitch - pitch_ref[0]) - 0.08 * args.pitch_hold * rate)
            rope_tq.append(float(tq[0, 0, 0]))
            r.set_external_force_and_torque(zf, tq, body_ids=[0])
    u._apply_action = apply_action
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    def low_z(li):
        side = ("left", "right")[li]; q = r.data.body_quat_w[:, feet[li], :]; p = r.data.body_pos_w[:, feet[li], :]
        h = p + quat_apply(q, getattr(u, f"_{side}_heel_local_offset")); t = p + quat_apply(q, getattr(u, f"_{side}_toe_local_offset"))
        return torch.minimum(h[:, 2], t[:, 2])
    obs, _ = env.reset()   # (the env's mass randomization writes masses on reset, so add mass after it)
    if args.inertia_scale != 1.0:
        view = r.root_physx_view; Iv = view.get_inertias().clone() * args.inertia_scale
        view.set_inertias(Iv, torch.arange(u.num_envs))
        print(f"[INERTIA] all body inertias x{args.inertia_scale}", flush=True)
    if args.add_mass > 0:        # point mass on the base: new mass, CoM and (parallel-axis) inertia about the new CoM
        view = r.root_physx_view; ids = torch.arange(u.num_envs); base = 0
        m = view.get_masses().clone(); c = view.get_coms().clone(); Iv = view.get_inertias().clone()
        M = float(m[0, base]); d = torch.tensor([float(x) for x in args.add_at.split(",")])
        def pa(e): return (e @ e) * torch.eye(3) - torch.outer(e, e)
        sh = args.add_mass * d / (M + args.add_mass)               # CoM shift
        I = Iv[0, base].reshape(3, 3) + M * pa(-sh) + args.add_mass * pa(d - sh)
        print(f"[MASS] base {M:.3f} kg + {args.add_mass} at {d.tolist()} | com quat {c[0, base, 3:].tolist()} | total {float(m[0].sum()) + args.add_mass:.2f} kg"
              f" | base I diag {Iv[0, base].reshape(3, 3).diagonal().tolist()} -> {I.diagonal().tolist()}", flush=True)
        m[:, base] += args.add_mass; c[:, base, :3] += sh; Iv[:, base] = I.reshape(9)
        view.set_masses(m, ids); view.set_coms(c, ids); view.set_inertias(Iv, ids)
    zero = torch.zeros(u.num_envs, u.cfg.action_space if isinstance(u.cfg.action_space, int) else 10, device=u.device)
    # ramp from the env's reset pose to the CSV's first targets over 1 s, then hold 2 s
    start = r.data.joint_pos.clone(); goal = start.clone(); goal[:, col] = T[0]
    rec = []; fell_at = None
    with torch.inference_mode():
        for i in range(150):
            a_ = min(1.0, i / 50.0); tgt[:] = start + a_ * (goal - start)
            _, _, te, _, _ = env.step(zero)
            if bool(te.any()): fell_at = "settle"
            if i % 10 == 9:
                gg = r.data.projected_gravity_b[0]; print(f"[REPLAY] settle {(i+1)*0.02:.1f}s roll {math.degrees(math.asin(float(gg[0]))):+.1f} pitch {math.degrees(math.asin(float(gg[1]))):+.1f}", flush=True)
        z0 = (low_z(0) + low_z(1)) / 2
        def slip_row():
            ex = quat_apply(r.data.root_quat_w[:1], torch.tensor([[1.0, 0.0, 0.0]], device=u.device))[0]   # base +x (left)
            ex = ex - ex[2] * torch.tensor([0.0, 0.0, 1.0], device=u.device); ex = ex / ex.norm()
            out = []
            for li in (0, 1):
                v = r.data.body_lin_vel_w[0, feet[li], :]
                out += [100 * float(v @ ex), float(100 * (low_z(li) - z0)[0])]
            return out
        for k, d in enumerate(rows):
            tgt[:, col] = T[k]; pitch_ref[0] = math.asin(max(-1.0, min(1.0, d["obs_imu_gravity_y"])))
            _, _, term, trunc, _ = env.step(zero)
            if bool(term.any()) and fell_at is None: fell_at = d["t_wall"]
            if os.environ.get("DEBUG") and (k < 10 or k % 100 == 0):
                gg = r.data.projected_gravity_b[0]; print(f"[DBG] row {k} term {term.tolist()} roll {math.degrees(math.asin(float(gg[0]))):+.1f} pitch {math.degrees(math.asin(float(gg[1]))):+.1f} z {float(r.data.root_pos_w[0,2]):.3f}", flush=True)
            g = r.data.projected_gravity_b[0].cpu().numpy()
            ph = (math.atan2(d["obs_phase_sin"], d["obs_phase_cos"]) / (2 * math.pi)) % 1.0
            hg = (d["obs_imu_gravity_x"], d["obs_imu_gravity_y"])
            rec.append([ph, math.degrees(math.asin(np.clip(hg[0], -1, 1))), math.degrees(math.asin(np.clip(hg[1], -1, 1))),
                        math.degrees(math.asin(np.clip(g[0], -1, 1))), math.degrees(math.asin(np.clip(g[1], -1, 1))),
                        float(100 * (low_z(0) - low_z(1))[0]), float(100 * (low_z(0) - z0)[0]), float(100 * (low_z(1) - z0)[0]),
                        abs(d.get("obs_command_vx", 0)) + abs(d.get("obs_command_vy", 0)) + abs(d.get("obs_command_wz", 0))]
                       + [math.degrees(float(r.data.joint_pos[0, c] - tgt[0, c])) for c in col]
                       + [d[f"_act_next_{j}"] - d[f"target_deg_{j}"] for j in HW] + slip_row()
                       + [math.degrees(d.get("obs_imu_ang_vel_z", 0.0)), math.degrees(float(r.data.root_ang_vel_b[0, 2])),
                          d.get("obs_command_vx", 0.0), d.get("obs_command_vy", 0.0), d.get("obs_command_wz", 0.0),
                          -float(r.data.root_lin_vel_b[0, 1]), float(r.data.root_lin_vel_b[0, 0])])
    a = np.array(rec)
    print(f"[REPLAY] {os.path.basename(args.csv or args.library)} t {args.t0}..{min(args.t1, rows[-1]['t_wall']):.1f} rows {len(rows)} friction {args.friction} k {args.k} zeta {args.zeta} torsional {args.torsional} yaw-friction {args.yaw_friction}"
          f" | sim fell at {fell_at}", flush=True)
    z = a[a[:, 8] < 1e-3]; print(f"[REPLAY] zero-command rows {len(z)}", flush=True)
    if args.library:
        b = np.minimum((a[:, 0] * 20).astype(int), 19)
        prof = np.array([a[b == k, 3].mean() for k in range(20)]); lz = np.array([a[b == k, 6].mean() for k in range(20)]); rz = np.array([a[b == k, 7].mean() for k in range(20)])
        n = len(rope_tq); tqr = np.sqrt(np.mean(np.square(rope_tq[n // 4:]))) if n else float("nan")
        print(f"[LIBSUM] {os.path.basename(args.library)} cmd {args.cmd} | sim fell at {fell_at} | roll rms {np.sqrt((a[:, 3] ** 2).mean()):.1f} "
              f"phase-profile {prof.min():+.1f}..{prof.max():+.1f} | pitch rms {np.sqrt(((a[:, 4] - a[:, 4].mean()) ** 2).mean()):.1f} "
              f"| lift L {lz.max():.1f} R {rz.max():.1f} cm | rope torque rms {tqr:.2f} N m", flush=True)
    # per command class: body yaw rate hw (IMU) vs sim, and the sim's own body velocity (base frame:
    # forward = -y, left = +x). The hardware has no velocity estimate; same leg motion, different floor/feet
    # -> different yaw rate = a turning sim-real gap.
    if not args.library:
        cx, cy, cw = a[:, 35], a[:, 36], a[:, 37]
        for nm, m in (("zero", (np.abs(cx) + np.abs(cy) + np.abs(cw)) < 1e-3), ("fwd", cx > 0.1), ("back", cx < -0.1),
                      ("turnL", cw > 0.2), ("turnR", cw < -0.2), ("strafeL", cy > 0.05), ("strafeR", cy < -0.05)):
            if m.sum() < 50: continue
            print(f"[YAW] {nm:7s} {m.sum() * 0.02:5.1f}s cmd vx {cx[m].mean():+.3f} vy {cy[m].mean():+.3f} wz {cw[m].mean():+.2f} | yaw rate hw {a[m, 33].mean():+6.1f} sim {a[m, 34].mean():+6.1f} deg/s | sim vel fwd {a[m, 38].mean():+.3f} left {a[m, 39].mean():+.3f} m/s", flush=True)
    for name, sel in (("all", a), ("zero", z)):
        if len(sel) < 50: continue
        b = np.minimum((sel[:, 0] * 20).astype(int), 19)
        print(f"[REPLAY] {name}: roll rms hw {np.sqrt((sel[:,1]**2).mean()):.1f} sim {np.sqrt((sel[:,3]**2).mean()):.1f} | pitch rms hw {np.sqrt(((sel[:,2]-sel[:,2].mean())**2).mean()):.1f} sim {np.sqrt(((sel[:,4]-sel[:,4].mean())**2).mean()):.1f}", flush=True)
        print("[REPLAY] phase | roll hw/sim | pitch hw/sim | sim L-above-R  Lz Rz (cm)", flush=True)
        for k in range(20):
            x = sel[b == k].mean(0)
            print(f"[REPLAY]  {k/20:.2f} | {x[1]:+5.1f} {x[3]:+5.1f} | {x[2]:+5.1f} {x[4]:+5.1f} | {x[5]:+5.1f}  {x[6]:+4.1f} {x[7]:+4.1f}", flush=True)
        hwr = np.array([np.nanmean(sel[b == k, 1]) for k in range(20)]); smr = np.array([np.nanmean(sel[b == k, 3]) for k in range(20)])
        pk = lambda lo, hi, f: f(np.array([sel[b == k, 5].mean() for k in range(int(lo * 20), int(hi * 20))]))
        print(f"[FIT] {name}: roll profile rmse {np.sqrt(((hwr - smr) ** 2).mean()):.2f} corr {np.corrcoef(hwr, smr)[0, 1]:.2f} | "
              f"sim Rpop {pk(0.20, 0.45, np.min):+.1f} Lpop {pk(0.70, 0.95, np.max):+.1f} cm (phase means) | "
              f"roll@0.30 hw {hwr[6]:+.1f} sim {smr[6]:+.1f}", flush=True)
        if args.slip:
            print("[SLIP] phase | sideways foot velocity while down (cm/s, + = left), L R | share of rows down L R", flush=True)
            for k in range(20):
                x = sel[b == k]; dl = x[:, 30] < 0.5; dr = x[:, 32] < 0.5
                print(f"[SLIP]  {k/20:.2f} | {np.mean(x[dl, 29]) if dl.any() else float('nan'):+6.1f} {np.mean(x[dr, 31]) if dr.any() else float('nan'):+6.1f} | {dl.mean():.2f} {dr.mean():.2f}", flush=True)
            dt = 0.02; dl = sel[:, 30] < 0.5; dr = sel[:, 32] < 0.5
            print(f"[SLIP] mean |sideways speed| while down: L {np.abs(sel[dl, 29]).mean():.1f} R {np.abs(sel[dr, 31]).mean():.1f} cm/s", flush=True)
        if args.joint_err:
            print("[JERR] phase | actual-target deg, hw/sim: " + " ".join(f"{j.replace('left_', 'L').replace('right_', 'R').replace('hip_', ''):>11s}" for j in HW), flush=True)
            for k in range(20):
                x = sel[b == k]
                print(f"[JERR]  {k/20:.2f} | " + " ".join(f"{np.nanmean(x[:, 19 + i]):+5.1f}/{np.nanmean(x[:, 9 + i]):+5.1f}" for i in range(10)), flush=True)
    sys.stdout.flush(); os._exit(0)
run()
