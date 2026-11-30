"""Shared by joint_gain_test.py (robot), joint_gain_test_sim.py (Isaac) and
analyze_joint_gain_test.py: the test plan (joint_gain_test_plan.json), the
per-tick target schedule of one kp/kd combination, and an FK check of how far
the feet stay above the stand. Both sides of a test build the schedule here,
so the robot and the sim get the exact same targets.

Angles in degrees, deploy convention (0 = the reference stand pose, the same
numbers as the sim joint angles). The right leg is mirrored: every right joint
angle is the negated left one (the walking stance is yaw -3/+3, roll -0.4/+0.5,
pitch -12.8/+11.8, knee +10.5/-8.9, ankle +1.3/-0.7).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")
JOINT_TYPES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
# deploy joint type -> fk_geometry.json key and sim joint name suffix
SHORT = {"hip_yaw": "yaw", "hip_roll": "roll", "hip_pitch": "pitch", "knee": "knee", "ankle": "ankle"}
MIRROR = {"left": 1.0, "right": -1.0}

# One tick of a combination's schedule: segment label, its index within the
# combination, the step level (deg, left side) or None, the chirp's
# instantaneous frequency and phase (or None), and the left-side delta from
# the test pose (deg).
Tick = tuple  # (segment, seg_idx, level_deg, freq_hz, phase_rad, delta_deg)


def load_plan(path: str | Path | None = None) -> dict:
    p = Path(path) if path else HERE / "joint_gain_test_plan.json"
    plan = json.loads(p.read_text())
    plan["_path"] = str(p)
    for name, g in plan["groups"].items():
        if g["joint"] not in JOINT_TYPES:
            raise ValueError(f"group {name}: joint must be one of {JOINT_TYPES}, got {g['joint']!r}")
    return plan


def joint_name(side: str, joint_type: str) -> str:
    return f"{side}_{joint_type}"


def sim_joint_name(side: str, joint_type: str) -> str:
    return f"Revolute_{side}_{SHORT[joint_type]}"


def test_pose(plan: dict) -> dict:
    """Full 10-joint test pose (deploy names), the right side mirrored."""
    left = {k: v for k, v in plan["test_pose_deg"].items() if not k.startswith("_")}
    pose = {}
    for jt in JOINT_TYPES:
        v = float(left.get(joint_name("left", jt), 0.0))
        for side in SIDES:
            pose[joint_name(side, jt)] = MIRROR[side] * v
    return pose


def combos(group: dict) -> list:
    """(kp, kd) pairs, kp ascending then kd ascending -- the order the robot
    runs them in (see skip_after_unstable)."""
    return [(float(kp), float(kd)) for kp in group["kp"] for kd in group["kd"]]


def skip_after_unstable(kp: float, kd: float, unstable: list) -> bool:
    """A combination is skipped once one with lower-or-equal kp and higher-or-
    equal kd chattered: more stiffness with less damping won't be calmer."""
    return any(kp >= ukp and kd <= ukd for ukp, ukd in unstable)


def schedule(plan: dict, group: dict) -> list:
    """Per control tick of one kp/kd combination: Tick tuples (see above)."""
    dt = plan["control_dt"]
    n = lambda s: max(1, int(round(s / dt)))
    ticks: list = []
    seg = 0

    def hold(label, level, seconds):
        nonlocal seg
        for _ in range(n(seconds)):
            ticks.append((label, seg, level, None, None, float(level)))
        seg += 1

    hold("settle", 0.0, plan["settle_s"])
    for a in group["step_levels_deg"]:
        for level in (a, 0.0, -a, 0.0):
            hold("step", float(level), plan["step_hold_s"])
    # log sweep f0 -> f1 over T: phase(t) = 2 pi f0 T / ln(k) * (k^(t/T) - 1), k = f1/f0
    f0, f1, T = plan["chirp_f0_hz"], plan["chirp_f1_hz"], plan["chirp_s"]
    k = f1 / f0
    amp, taper = group["chirp_amp_deg"], plan["chirp_taper_s"]
    last = 0.0
    for i in range(n(T)):
        t = i * dt
        phase = 2.0 * math.pi * f0 * T / math.log(k) * (k ** (t / T) - 1.0)
        env = min(1.0, t / taper, (T - t) / taper) if taper > 0 else 1.0
        last = amp * env * math.sin(phase)
        ticks.append(("chirp", seg, None, f0 * k ** (t / T), phase, last))
    seg += 1
    hold("rest", 0.0, plan["rest_s"])
    return ticks


def combo_seconds(plan: dict, group: dict) -> float:
    return len(schedule(plan, group)) * plan["control_dt"]


# ---------------------------------------------------------------------------
# FK: lowest heel/toe point of each foot, relative to the stand pose (all 0)
# ---------------------------------------------------------------------------
_FK = None


def _rod(axis, a):
    kx, ky, kz = axis
    c, s, v = math.cos(a), math.sin(a), 1.0 - math.cos(a)
    return [[c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v]]


def _mv(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def _mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def foot_lowest_z(side: str, pose_deg: dict) -> float:
    """Lowest heel/toe point of one foot in the base frame (m, z up), FK from
    fk_geometry.json. pose_deg: deploy joint names -> deg (missing = 0)."""
    global _FK
    if _FK is None:
        _FK = json.loads((HERE / "fk_geometry.json").read_text())
    leg = _FK["legs"][side]
    R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    p = [0.0, 0.0, 0.0]
    inv = {v: k for k, v in SHORT.items()}
    for st in leg["chain"]:
        ang = math.radians(pose_deg.get(joint_name(side, inv[st["joint"]]), 0.0))
        Rk = _rod(st["axis"], st["sign"] * ang)
        piv = st["pivot"]
        d = [piv[i] - _mv(Rk, piv)[i] for i in range(3)]
        p = [p[i] + _mv(R, d)[i] for i in range(3)]
        R = _mm(R, Rk)
    return min(p[2] + _mv(R, leg[k])[2] for k in ("heel", "toe"))


def clearance_cm(plan: dict, group: dict) -> dict:
    """Per side: the lowest foot point over the whole schedule of this group,
    relative to the stand pose (cm, + = higher than on the stand)."""
    pose = test_pose(plan)
    out = {}
    for side in SIDES:
        z0 = foot_lowest_z(side, {})
        deltas = {t[5] for t in schedule(plan, group)}
        jn = joint_name(side, group["joint"])
        worst = min(foot_lowest_z(side, {**pose, jn: pose[jn] + MIRROR[side] * d}) for d in deltas)
        out[side] = 100.0 * (worst - z0)
    return out
