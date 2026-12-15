"""Shared by floor_probe_test.py (robot), floor_probe_sim.py (Isaac) and
analyze_floor_probe.py: the floor probe plan (floor_probe_plan.json) and the
per-tick target schedule. Both sides build the schedule here, so the robot and
the sim get exactly the same joint targets.

The robot stands on the floor (rope slack, as a safety net) at the walking
rest pose = the gait library's zero-command pose at phase 0. No policy: every
target is scripted. Tests (kinds):

  sway_chirp    both hip rolls together (the same raw sign = the gait's
                sideways weight shift, legs tilting the same way) in a log
                sine sweep; feet stay planted. -> body roll response vs
                frequency.
  sway_steps    the same motion as holds at +-levels. -> static body roll per
                degree of hip roll.
  yaw_counter   both hip yaws together (the same raw sign: the pelvis turns
                relative to both planted feet), holds at +-levels. -> how
                much the body really turns, i.e. how well both feet grip.
  steps         single gait-library steps with a double-support pause
                between them: phase 0 -> 0.5 (left step), hold, 0.5 -> 1.0
                (right step), hold; at a command (in place, turn, back) and
                with the hip-roll sway scaled. -> body roll, foot lift and
                yaw per step.

Angles in degrees, deploy joint names (left_hip_yaw ...), the same numbers as
the sim joint angles (deploy convention = sim convention).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")
JOINT_TYPES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
SHORT = {"hip_yaw": "yaw", "hip_roll": "roll", "hip_pitch": "pitch", "knee": "knee", "ankle": "ankle"}
JOINTS = [f"{s}_{jt}" for jt in JOINT_TYPES for s in SIDES]   # left_hip_yaw, right_hip_yaw, left_hip_roll, ...
DEFAULT_LIBRARY = HERE.parent.parent / "rl/source/droidplayground/droidplayground/tasks/direct/droidplayground/gait_library_1x_v8.npz"

# One tick: (test name, segment label, segment index within the test, extra
# value (chirp frequency Hz / hold level deg / gait phase), targets dict)
Tick = tuple


def sim_joint_name(deploy_name: str) -> str:
    side, jt = deploy_name.split("_", 1)
    return f"Revolute_{side}_{SHORT[jt]}"


def load_plan(path: str | Path | None = None) -> dict:
    p = Path(path) if path else HERE / "floor_probe_plan.json"
    plan = json.loads(p.read_text())
    plan["_path"] = str(p)
    return plan


class Library:
    """The gait library (joint_pos_deg over command grid x phase), trilinear
    in the command and linear in the phase -- the same interpolation as
    QminiLegEnv's GaitLibrary and walk_command.ReferenceGait."""

    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=True)
        self.path = str(path)
        self.axes = [np.asarray(z[k], float) for k in ("vx", "vy", "wz")]
        self.q = np.asarray(z["joint_pos_deg"], float)            # (nx, ny, nz, nph, 10)
        self.period = np.asarray(z["period_s"], float)
        self.nph = self.q.shape[3]
        lib_to_deploy = {"yaw": "hip_yaw", "roll": "hip_roll", "pitch": "hip_pitch", "knee": "knee", "ankle": "ankle"}
        self.names = []
        for n in z["joint_order"]:
            side, j = str(n).split("_", 1)
            self.names.append(f"{side}_{lib_to_deploy[j]}")

    def _corners(self, cmd):
        out = []
        for v, ax in zip(cmd, self.axes):
            v = min(max(float(v), ax[0]), ax[-1])
            i = int(np.clip(np.searchsorted(ax, v) - 1, 0, len(ax) - 2))
            out.append((i, (v - ax[i]) / (ax[i + 1] - ax[i])))
        return out

    def _tri(self, table, cmd):
        (ix, fx), (iy, fy), (iz, fz) = self._corners(cmd)
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                    if w:
                        out = out + w * table[ix + dx, iy + dy, iz + dz]
        return out

    def period_s(self, cmd) -> float:
        return float(self._tri(self.period, cmd))

    def pose(self, cmd, phase) -> dict:
        c = self._tri(self.q, cmd)                                    # (nph, 10)
        x = (phase % 1.0) * self.nph
        i0 = int(math.floor(x)) % self.nph
        i1 = (i0 + 1) % self.nph
        a = x - math.floor(x)
        v = c[i0] + a * (c[i1] - c[i0])
        return dict(zip(self.names, (float(t) for t in v)))


def rest_pose(lib: Library) -> dict:
    """The walking rest pose = robot_deploy.py's (reference stance at zero
    command, phase 0, startup_offset_deg 0)."""
    return lib.pose((0.0, 0.0, 0.0), 0.0)


def _smooth(a: float) -> float:
    """0..1 -> 0..1 cosine ease (zero velocity at both ends)."""
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, a)))


def schedule(plan: dict, lib: Library, tests: list | None = None) -> list:
    """Every tick of the selected tests (default: all, in plan order). Each
    test starts and ends at the rest pose."""
    dt = plan["control_dt"]
    n = lambda s: max(1, int(round(s / dt)))
    rest = rest_pose(lib)
    ticks: list = []

    for test in plan["tests"]:
        name = test["name"]
        if tests and name not in tests:
            continue
        kind = test["kind"]
        seg = 0
        cur = dict(rest)

        def add(label, extra, targets):
            ticks.append((name, label, seg, extra, dict(targets)))

        def move_to(goal, seconds, label="move"):
            nonlocal cur, seg
            start = dict(cur)
            k = n(seconds)
            for i in range(1, k + 1):
                a = _smooth(i / k)
                add(label, None, {j: start[j] + a * (goal[j] - start[j]) for j in JOINTS})
            cur = dict(goal)
            seg += 1

        def hold(seconds, label="hold", extra=None):
            nonlocal seg
            for _ in range(n(seconds)):
                add(label, extra, cur)
            seg += 1

        hold(plan["settle_s"], "settle")
        if kind in ("sway_steps", "yaw_counter"):
            jt = "hip_roll" if kind == "sway_steps" else "hip_yaw"
            for lvl in test["levels_deg"]:
                for d in (lvl, 0.0, -lvl, 0.0):
                    goal = dict(rest)
                    for s in SIDES:                      # the same raw sign on both legs (see the module doc)
                        goal[f"{s}_{jt}"] = rest[f"{s}_{jt}"] + d
                    move_to(goal, test["ramp_s"], "ramp")
                    hold(test["hold_s"], "hold", d)
        elif kind == "sway_chirp":
            f0, f1, T, amp, taper = test["f0_hz"], test["f1_hz"], test["seconds"], test["amp_deg"], test["taper_s"]
            k = f1 / f0
            for i in range(n(T)):
                t = i * dt
                ph = 2.0 * math.pi * f0 * T / math.log(k) * (k ** (t / T) - 1.0)
                env = min(1.0, t / taper, (T - t) / taper) if taper > 0 else 1.0
                d = amp * env * math.sin(ph)
                tg = dict(rest)
                for s in SIDES:
                    tg[f"{s}_hip_roll"] = rest[f"{s}_hip_roll"] + d
                add("chirp", f0 * k ** (t / T), tg)
            cur = dict(rest)
            seg += 1
        elif kind == "steps":
            cmd = tuple(float(v) for v in test["cmd"])
            P = lib.period_s(cmd)
            for scale in test["sway_scales"]:
                def gait(phase):
                    q = lib.pose(cmd, phase)
                    for s in SIDES:                      # scale the hip-roll sway about the rest roll
                        j = f"{s}_hip_roll"
                        q[j] = rest[j] + scale * (q[j] - rest[j])
                    return q
                move_to(gait(0.0), test["pose_move_s"], "to_start")
                hold(test["pause_s"], "pause", scale)
                for _ in range(test["pairs"]):
                    for p0 in (0.0, 0.5):                # left step, then right step
                        k = n(0.5 * P)
                        for i in range(1, k + 1):
                            ph = p0 + 0.5 * i / k
                            cur = gait(ph)
                            add("step_L" if p0 == 0.0 else "step_R", ph % 1.0, cur)
                        seg += 1
                        hold(test["pause_s"], "pause", scale)
        else:
            raise ValueError(f"test {name}: unknown kind {kind!r}")
        move_to(rest, plan["return_s"], "return")
        hold(plan["between_s"], "between")
    return ticks


def tests_in(plan: dict, arg: str | None) -> list:
    names = [t["name"] for t in plan["tests"]]
    if not arg:
        return names
    sel = [s.strip() for s in arg.split(",") if s.strip()]
    bad = [s for s in sel if s not in names]
    if bad:
        raise SystemExit(f"unknown test(s) {bad}; the plan has {names}")
    return sel


def summary(plan: dict, ticks: list) -> list:
    """Per test: (name, seconds, max per-tick target step (deg) and its joint,
    target range per joint)."""
    dt = plan["control_dt"]
    out = []
    names = []
    for t in ticks:
        if not names or names[-1] != t[0]:
            names.append(t[0])
    for name in names:
        tt = [t for t in ticks if t[0] == name]
        mx, mj = 0.0, ""
        for a, b in zip(tt, tt[1:]):
            for j in JOINTS:
                d = abs(b[4][j] - a[4][j])
                if d > mx:
                    mx, mj = d, j
        rng = {j: (min(t[4][j] for t in tt), max(t[4][j] for t in tt)) for j in JOINTS}
        out.append((name, len(tt) * dt, mx, mj, rng))
    return out
