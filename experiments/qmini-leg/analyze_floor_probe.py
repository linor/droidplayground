#!/usr/bin/env python3
"""Compare floor probe runs: the robot (floor_probe_test.py CSV) and/or sim
runs (floor_probe_sim.py NPZ), the same metrics for each, side by side.

    python3 analyze_floor_probe.py logs/floor_probe_<ts>.csv sim_a.npz sim_b.npz [--delay 1]

Per run (columns), per test:
  sway_steps   body roll per degree of hip-roll sway (static gain, from the
               holds), and the stance tilt at the rest pose.
  sway_chirp   body roll gain (deg per deg of hip roll) and phase lag vs
               frequency.
  yaw_counter  body yaw per degree of hip-yaw counter-rotation (gyro
               integrated over each ramp + hold): 1 = both feet grip, 0 = they
               slip and the pelvis stays put.
  steps        per test and sway scale, the median over steps: body roll
               peak in the direction the hip-roll sway leans it, the roll
               rocking left in the pause after the step (rms), swing-foot lift (FK, IMU up
               vector -- the same method for robot and sim), body yaw per
               step (gyro integrated), body pitch (mean), and whether the
               robot fell (tilt > 30 deg).
For a sim NPZ, --delay picks the env (target delay in ticks); the sim's true
foot heights are printed too (sim lift true).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import floor_probe_plan as FP  # noqa: E402

FK = json.loads((HERE / "fk_geometry.json").read_text())
FKJ = {"yaw": "hip_yaw", "roll": "hip_roll", "pitch": "hip_pitch", "knee": "knee", "ankle": "ankle"}


def _rod(axis, a):
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def foot_low(side: str, ang: dict, up: np.ndarray) -> float:
    """Lowest heel/toe point of one foot along `up` (base frame), FK from fk_geometry.json."""
    R, p = np.eye(3), np.zeros(3)
    for st in FK["legs"][side]["chain"]:
        piv = np.asarray(st["pivot"])
        Rk = _rod(st["axis"], st["sign"] * math.radians(ang[f"{side}_{FKJ[st['joint']]}"]))
        p = p + R @ (piv - Rk @ piv)
        R = R @ Rk
    return min(float((p + R @ np.asarray(FK["legs"][side][k])) @ up) for k in ("heel", "toe"))


class Run:
    """One run in a common form: per tick labels + arrays (T, ...)."""

    def __init__(self, label, test, lab, seg, extra, target, actual, tau, grav, gyro, true_lift=None):
        self.label, self.test, self.lab, self.seg, self.extra = label, test, lab, seg, extra
        self.target, self.actual, self.tau, self.grav, self.gyro = target, actual, tau, grav, gyro
        self.true_lift = true_lift
        self.roll = np.degrees(np.arcsin(np.clip(grav[:, 0], -1, 1)))
        self.pitch = np.degrees(np.arcsin(np.clip(grav[:, 1], -1, 1)))
        self.tilt = np.degrees(np.arcsin(np.clip(np.linalg.norm(grav[:, :2], axis=1), 0, 1)))
        self.yawrate = np.degrees(gyro[:, 2])
        # gyro z bias (the robot's reads ~+0.74 deg/s standing still): the median over
        # the still settle phases, removed before any yaw is integrated
        still = lab == "settle"
        self.gyro_bias_dps = float(np.median(self.yawrate[still])) if still.any() else 0.0
        self.yawrate = self.yawrate - self.gyro_bias_dps
        self.J = {j: i for i, j in enumerate(FP.JOINTS)}


def load_csv(path: str) -> Run:
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    arr = lambda pre: np.stack([f(f"{pre}{j}") for j in FP.JOINTS], axis=1)
    # output-side torque (sim convention) when logged (2026-12-18+), else the raw rotor-side estimate
    tau = arr("tau_out_") if f"tau_out_{FP.JOINTS[0]}" in rows[0] else arr("tau_")
    return Run(Path(path).stem, np.array([r["test"] for r in rows]), np.array([r["label"] for r in rows]),
               np.array([int(r["seg"]) for r in rows]), f("extra"), arr("target_deg_"), arr("actual_deg_"),
               tau, np.stack([f(f"obs_imu_gravity_{a}") for a in "xyz"], 1),
               np.stack([f(f"obs_imu_ang_vel_{a}") for a in "xyz"], 1))


def load_npz(path: str, delay: int, true_tilt: bool = False) -> Run:
    z = np.load(path, allow_pickle=True)
    delays = list(z["delays"])
    e = delays.index(delay) if delay in delays else 0
    s = json.loads(str(z["settings"]))
    lab = f"{Path(path).stem} (d{delays[e]})"
    fz = z["foot_z"][:, e]
    # the tilt the robot's IMU would report (its complementary filter, floor_probe_sim --imu-filter),
    # if recorded; --true-tilt for the sim's true body tilt
    grav = z["gravity_b"][:, e]
    if not true_tilt and "gravity_obs" in z and np.abs(z["gravity_obs"][:, e]).sum() > 0:
        grav = z["gravity_obs"][:, e]
    else:
        lab += " true"
    return Run(lab, z["tick_test"], z["tick_label"], z["tick_seg"], z["tick_extra"], z["target"][:, e],
               z["actual"][:, e], z["tau"][:, e], grav, z["ang_vel_b"][:, e],
               true_lift=fz)


def up_vec(run: Run, i: int) -> np.ndarray:
    g = run.grav[i]
    return -g / np.linalg.norm(g)


def metrics(run: Run, plan: dict, lib: FP.Library) -> dict:
    out = {}
    dt = plan["control_dt"]
    rest = FP.rest_pose(lib)
    jr = [run.J["left_hip_roll"], run.J["right_hip_roll"]]
    jy = [run.J["left_hip_yaw"], run.J["right_hip_yaw"]]
    for t in dict.fromkeys(run.test):
        m = run.test == t
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        fell = bool((run.tilt[m] > 30).any())
        kind = next((x["kind"] for x in plan["tests"] if x["name"] == t), None)
        res = {"fell": fell}
        if kind == "sway_steps":
            holds = {}
            for sg in np.unique(run.seg[m & (run.lab == "hold")]):
                mm = m & (run.seg == sg)
                ii = np.flatnonzero(mm)
                ii = ii[len(ii) // 3:]
                lvl = float(run.extra[ii[0]])
                holds.setdefault(lvl, []).append(float(run.roll[ii].mean()))
            base = np.mean(holds.get(0.0, [0.0]))
            res["rest_roll"] = base
            res["gain"] = {lvl: (np.mean(v) - base) / lvl for lvl, v in sorted(holds.items()) if lvl != 0}
            # the hip roll the joints actually reached, per degree commanded
            rest_roll = np.mean([rest["left_hip_roll"], rest["right_hip_roll"]])
            track = {}
            for sg in np.unique(run.seg[m & (run.lab == "hold")]):
                ii = np.flatnonzero(m & (run.seg == sg))
                lvl = float(run.extra[ii[0]])
                if lvl != 0:
                    track.setdefault(lvl, []).append((run.actual[ii[-10:]][:, jr].mean() - rest_roll) / lvl)
            res["hip_track"] = {lvl: float(np.mean(v)) for lvl, v in track.items()}
        elif kind == "sway_chirp":
            mm = m & (run.lab == "chirp")
            ii = np.flatnonzero(mm)
            d = run.target[ii][:, jr].mean(1) - np.mean([rest["left_hip_roll"], rest["right_hip_roll"]])
            roll = run.roll[ii] - run.roll[ii].mean()
            f = run.extra[ii]
            band = {}
            for fc in (0.3, 0.5, 0.7, 1.0, 1.4, 1.9):
                w = np.abs(np.log(f / fc)) < 0.12
                if w.sum() < 25:
                    continue
                dd = d[w]
                ddot = np.gradient(d)[w] / dt / (2 * math.pi * fc)
                A = np.stack([dd, ddot, np.ones_like(dd)], 1)
                c, *_ = np.linalg.lstsq(A, roll[w], rcond=None)
                band[fc] = (math.hypot(c[0], c[1]), math.degrees(math.atan2(c[1], c[0])))
            res["band"] = band
        elif kind == "yaw_counter":
            gains, gains_act = {}, {}
            for sg in np.unique(run.seg[m & (run.lab == "hold")]):
                ii_hold = np.flatnonzero(m & (run.seg == sg))
                ii_ramp = np.flatnonzero(m & (run.seg == sg - 1))
                ii = np.concatenate([ii_ramp, ii_hold])
                cmd_change = run.target[ii[-1]][jy].mean() - run.target[ii[0] - 1][jy].mean()
                if abs(cmd_change) < 0.5:
                    continue
                yaw = float(np.sum(run.yawrate[ii]) * dt)
                gains.setdefault(round(abs(cmd_change), 1), []).append(yaw / cmd_change)
                act_change = run.actual[ii[-1]][jy].mean() - run.actual[ii[0] - 1][jy].mean()
                gains_act.setdefault(round(abs(cmd_change), 1), []).append(yaw / act_change)
            res["yaw_per_deg"] = {k: float(np.mean(v)) for k, v in sorted(gains.items())}
            res["yaw_per_deg_act"] = {k: float(np.mean(v)) for k, v in sorted(gains_act.items())}
        elif kind == "steps":
            per = {}
            segs = np.unique(run.seg[m & np.isin(run.lab, ["step_L", "step_R"])])
            for sg in segs:
                ii = np.flatnonzero(m & (run.seg == sg))
                if not len(ii):
                    continue
                side = "left" if run.lab[ii[0]] == "step_L" else "right"
                other = "right" if side == "left" else "left"
                nxt = np.flatnonzero(m & (run.seg == sg + 1))            # the pause after the step
                scale = float(run.extra[nxt[0]]) if len(nxt) else np.nan
                lift = []
                for i in ii:
                    up = up_vec(run, i)
                    ang = {j: run.actual[i, run.J[j]] for j in FP.JOINTS}
                    lift.append(foot_low(side, ang, up) - foot_low(other, ang, up))
                roll = run.roll[ii] - run.roll[ii[0]]
                # the lean the sway asks for: the sign of the hip-roll sway in this step
                sway = run.target[ii][:, jr].mean(1) - run.target[ii[0]][jr].mean()
                sgn = 1.0 if sway[np.argmax(np.abs(sway))] >= 0 else -1.0
                # rocking left over in the pause after the step: roll rms about its mean
                ring = float(np.std(run.roll[nxt])) if len(nxt) else np.nan
                # body yaw twist over the step and its pause (peak-to-peak, deg) and the hip yaw
                # joints' own swing in that time (robot: twist below the encoders shows as twist >> hip)
                jj = np.concatenate([ii, nxt])
                yaw_ang = np.cumsum(run.yawrate[jj]) * dt
                hy = run.actual[jj][:, jy]
                rec_tw = {"twist": float(yaw_ang.max() - yaw_ang.min()), "hip_yaw_pp": float((hy.max(0) - hy.min(0)).mean())}
                rec = {"lift_cm": 100 * max(lift), "roll_pk": float(sgn * np.max(sgn * roll)), "ring": ring, **rec_tw,
                       "yaw_deg": float(np.sum(run.yawrate[np.concatenate([ii, nxt])]) * dt),
                       "pitch": float(run.pitch[ii].mean()), "fell": bool((run.tilt[ii] > 30).any())}
                if run.true_lift is not None:
                    k = 0 if side == "left" else 1
                    rec["true_lift_cm"] = 100 * float((run.true_lift[ii, k] - run.true_lift[ii, 1 - k]).max())
                per.setdefault((scale, side), []).append(rec)
            res["steps"] = per
        out[t] = res
    return out


def fmt_steps(per: dict, key: str, scale, side) -> str:
    v = [r[key] for r in per.get((scale, side), []) if not r["fell"] and key in r]
    return f"{np.median(v):+6.2f}" if v else "   -  "


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="robot CSV and/or sim NPZ files")
    ap.add_argument("--delay", type=int, default=1, help="sim env (target delay in ticks)")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--true-tilt", action="store_true", help="sim runs: the true body tilt, not the IMU-filtered one")
    args = ap.parse_args()
    plan = FP.load_plan(args.plan)
    lib = FP.Library(plan.get("library") or FP.DEFAULT_LIBRARY)
    runs = [load_npz(p, args.delay, args.true_tilt) if p.endswith(".npz") else load_csv(p) for p in args.runs]
    M = [metrics(r, plan, lib) for r in runs]
    W = 16
    head = lambda: print(f"{'':34s}" + "".join(f"{r.label[:W - 1]:>{W}s}" for r in runs))
    for test in plan["tests"]:
        t, kind = test["name"], test["kind"]
        if not any(t in m for m in M):
            continue
        print(f"\n=== {t} ({kind})")
        head()
        cell = lambda m, fn: (fn(m[t]) if t in m else "-")
        row = lambda lab, fn: print(f"{lab:34s}" + "".join(f"{cell(m, fn):>{W}s}" for m in M))
        row("fell (tilt > 30)", lambda x: "FELL" if x["fell"] else "no")
        if kind == "sway_steps":
            row("roll at rest (deg)", lambda x: f"{x['rest_roll']:+.2f}")
            for lvl in test["levels_deg"]:
                row(f"body roll / hip roll, +-{lvl} deg", lambda x, l=lvl: f"{np.mean([x['gain'].get(l, np.nan), x['gain'].get(-l, np.nan)]):+.3f}")
                row(f"  hip roll reached / cmd, {lvl}", lambda x, l=lvl: f"{np.mean([x['hip_track'].get(l, np.nan), x['hip_track'].get(-l, np.nan)]):.2f}")
        elif kind == "sway_chirp":
            for fc in (0.3, 0.5, 0.7, 1.0, 1.4, 1.9):
                row(f"roll gain / phase @ {fc} Hz", lambda x, f=fc: (f"{x['band'][f][0]:.2f} {x['band'][f][1]:+4.0f}" if f in x["band"] else "-"))
        elif kind == "yaw_counter":
            for lvl in sorted({abs(v) for v in test["levels_deg"]}):
                row(f"body yaw / hip yaw, step {lvl} deg", lambda x, l=lvl: (f"{x['yaw_per_deg'][float(l)]:+.2f}" if float(l) in x["yaw_per_deg"] else "-"))
                row(f"  per deg of hip yaw REACHED, {lvl}", lambda x, l=lvl: (f"{x['yaw_per_deg_act'][float(l)]:+.2f}" if float(l) in x["yaw_per_deg_act"] else "-"))
        elif kind == "steps":
            for scale in test["sway_scales"]:
                for side in FP.SIDES:
                    tag = f"x{scale:g} {side[0].upper()}"
                    row(f"{tag} lift FK (cm)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "lift_cm", s, sd))
                    if any(r.true_lift is not None for r in runs):
                        row(f"{tag} lift sim true (cm)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "true_lift_cm", s, sd))
                    row(f"{tag} roll lean peak (deg)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "roll_pk", s, sd))
                    row(f"{tag} roll rocking after (rms)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "ring", s, sd))
                    row(f"{tag} yaw per step (deg)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "yaw_deg", s, sd))
                    row(f"{tag} yaw twist p-p / hip yaw p-p", lambda x, s=scale, sd=side: (fmt_steps(x["steps"], "twist", s, sd).strip() + "/" + fmt_steps(x["steps"], "hip_yaw_pp", s, sd).strip()))
                    row(f"{tag} pitch mean (deg)", lambda x, s=scale, sd=side: fmt_steps(x["steps"], "pitch", s, sd))


if __name__ == "__main__":
    main()
