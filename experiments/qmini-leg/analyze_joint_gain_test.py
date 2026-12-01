#!/usr/bin/env python3
"""Analysis of joint_gain_test.py (robot) and joint_gain_test_sim.py (Isaac) runs.

    python3 analyze_joint_gain_test.py logs/joint_gain_test_20261201_150000.csv            # robot only
    python3 analyze_joint_gain_test.py logs/joint_gain_test_*.csv --sim logs/joint_gain_test_sim_*.npz
    python3 analyze_joint_gain_test.py --sim logs/joint_gain_test_sim_*.npz                # sim only

Per joint type, kp/kd and leg:
  steps  -- t50: time to half of the step (ms, from the tick the target changed;
            includes the 20 ms between a send and the next reading), over: overshoot
            (fraction of the step), static: shortfall at the end of the hold (deg, for
            the 1 deg steps -- friction / gravity sag show up here)
  sweep  -- gain and lag (ms) of the measured angle against the target at 1 / 2.5 /
            4 Hz (the gait runs at ~0.6 Hz with harmonics), and the response gain
            (slope of actual(k+1) on target(k), the number the stage-12 sim fit used)
Then a proposal per joint from the robot data (stable, overshoot <= --max-overshoot on
the 3 deg steps, highest sweep gain at 2.5 Hz, lower kp on a tie), and with --sim the
sim setting (stiffness scale, damping scale, delay, dt) that responds most like the
robot, per kp/kd and overall. Sim runs where the torque sits at the actuator limit are
flagged: at the training physics dt a high kd goes numerically unstable.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import joint_test_plan as P

BANDS = (1.0, 2.5, 4.0)


def metrics(target, actual, sched, plan, group) -> dict:
    """target / actual (deg) per tick of one leg; sched: P.schedule(); arrays may be
    shorter than sched (a combination stopped early)."""
    dt = plan["control_dt"]
    n = min(len(target), len(actual))
    out = {"steps": defaultdict(list), "bands": {}, "resp_gain": float("nan"), "d2": 0.0}
    seg_ranges = defaultdict(list)
    for k in range(n):
        seg_ranges[sched[k][1]].append(k)
    for segi, ks in seg_ranges.items():
        label = sched[ks[0]][0]
        k0, k1 = ks[0], ks[-1] + 1
        if label != "chirp" and len(ks) >= 4:
            h = actual[max(k0, k1 - int(round(plan["chatter_window_s"] / dt))):k1]
            if len(h) >= 3:
                out["d2"] = max(out["d2"], float(np.mean(np.abs(np.diff(h, 2)))))
        if label == "step" and k0 > 0 and k1 - k0 == int(round(plan["step_hold_s"] / dt)):
            delta = target[k0] - target[k0 - 1]
            if abs(delta) < 1e-6:
                continue
            y = (actual[k0:k1] - actual[k0]) / delta
            above = np.nonzero(y >= 0.5)[0]
            if len(above):
                j = above[0]
                frac = (0.5 - y[j - 1]) / (y[j] - y[j - 1]) if j > 0 and y[j] != y[j - 1] else 0.0
                t50 = (j - 1 + frac) * dt * 1000 if j > 0 else 0.0
            else:
                t50 = float("nan")
            tail = y[-max(2, int(round(0.2 / dt))):]
            out["steps"][round(abs(delta), 3)].append(
                {"t50": t50, "over": max(0.0, float(y.max()) - 1.0), "static": (1.0 - float(tail.mean())) * abs(delta)})
        if label == "chirp" and k1 - k0 > 20:
            ks_a = np.arange(k0, k1)
            freq = np.array([sched[k][3] for k in ks_a])
            phase = np.array([sched[k][4] for k in ks_a])
            t_in = (ks_a - k0) * dt
            core = (t_in >= plan["chirp_taper_s"]) & (t_in <= plan["chirp_s"] - plan["chirp_taper_s"])
            tg, ac = target[k0:k1], actual[k0:k1]
            if len(tg) > 3:
                a, b = tg[:-1] - tg[:-1].mean(), ac[1:] - ac[1:].mean()
                out["resp_gain"] = float(np.dot(a, b) / np.dot(a, a))
            for fc in BANDS:
                m = core & (freq > fc / 1.2) & (freq < fc * 1.2)
                if m.sum() < 8:
                    continue
                A = np.stack([np.cos(phase[m]), np.sin(phase[m]), np.ones(m.sum())], 1)
                ct = np.linalg.lstsq(A, tg[m], rcond=None)[0]
                ca = np.linalg.lstsq(A, ac[m], rcond=None)[0]
                H = complex(ca[0], -ca[1]) / complex(ct[0], -ct[1])
                lag = (-math.atan2(H.imag, H.real)) % (2 * math.pi) / (2 * math.pi * fc) * 1000
                out["bands"][fc] = (abs(H), lag)
    return out


def summarize(m: dict, levels) -> dict:
    """Flat numbers: t50 / overshoot at the middle step level, static error at the
    smallest, the band gains/lags, response gain, chatter."""
    lv = sorted(levels)
    mid, small = lv[len(lv) // 2], lv[0]
    pick = lambda lev, key: float(np.nanmean([s[key] for s in m["steps"].get(round(lev, 3), [])])) \
        if m["steps"].get(round(lev, 3)) else float("nan")
    s = {"t50": pick(mid, "t50"), "over": pick(mid, "over"), "static": pick(small, "static"),
         "resp_gain": m["resp_gain"], "d2": m["d2"]}
    for fc in BANDS:
        g, l = m["bands"].get(fc, (float("nan"), float("nan")))
        s[f"g{fc}"], s[f"lag{fc}"] = g, l
    return s


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_robot(csv_path: Path) -> list:
    meta_path = csv_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    plan = meta.get("plan") or P.load_plan()
    status = {(c["group"], c["combo"]): c for c in meta.get("combos", [])}
    rows = defaultdict(lambda: {"left": ([], []), "right": ([], [])})
    keys = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            key = (r["group"], int(r["combo"]))
            keys[key] = (float(r["kp"]), float(r["kd"]))
            tg, ac = rows[key][r["side"]]
            tg.append(float(r["target_deg"]))
            ac.append(float(r["actual_deg"]))
    recs = []
    for (g, ci), sides in rows.items():
        kp, kd = keys[(g, ci)]
        st = status.get((g, ci), {})
        for side, (tg, ac) in sides.items():
            recs.append({"source": csv_path.name, "group": g, "kp": kp, "kd": kd, "side": side,
                         "status": st.get("status", "?"), "peak_temp": st.get("peak_temp_c"),
                         "target": np.array(tg), "actual": np.array(ac), "plan": plan, "sim": None})
    for c in meta.get("combos", []):        # combinations that never ran (skipped after chatter)
        if c["status"] == "skipped" and (c["group"], c["combo"]) not in rows:
            for side in P.SIDES:
                recs.append({"source": csv_path.name, "group": c["group"], "kp": c["kp"], "kd": c["kd"],
                             "side": side, "status": "skipped", "peak_temp": None, "target": np.zeros(0),
                             "actual": np.zeros(0), "plan": plan, "sim": None})
    return recs


def load_sim(npz_path: Path) -> list:
    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}          # every z[k] access decompresses the whole array again
    plan = json.loads(str(d["plan"]))
    dt_div = int(d["dt_div"]) if "dt_div" in d else 1
    recs = []
    for e in range(len(d["group"])):
        n = int(d["n_ticks"][e])
        tau = np.abs(d["tau"][:n, e])
        sat = float((tau > 0.995 * tau.max()).mean()) if tau.max() > 17.0 else 0.0
        for si, side in enumerate(P.SIDES):
            recs.append({"source": npz_path.name, "group": str(d["group"][e]), "kp": float(d["kp"][e]),
                         "kd": float(d["kd"][e]), "side": side, "status": "sim-unstable" if sat > 0.05 else "ok",
                         "peak_temp": None, "target": d["target"][:n, e, si], "actual": d["actual"][:n, e, si],
                         "plan": plan, "sim": (float(d["stiffness_scale"][e]), float(d["damping_scale"][e]),
                                               int(d["delay"][e]), dt_div)
                         + ((float(d["friction"][e]),) if "friction" in d else ())
                         + ((float(d["roll_armature"][e]),) if "roll_armature" in d and not np.isnan(d["roll_armature"][e]) else ())
                         + ((float(d["viscous"][e]),) if "viscous" in d else ())})
    return recs


def add_summary(recs: list):
    for r in recs:
        grp = r["plan"]["groups"][r["group"]]
        if len(r["target"]) == 0:
            r["s"] = None
            continue
        sched = P.schedule(r["plan"], grp)
        r["s"] = summarize(metrics(r["target"], r["actual"], sched, r["plan"], grp), grp["step_levels_deg"])


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------
def fmt(v, spec):
    return "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def table(recs: list, title: str):
    print(f"\n=== {title}")
    hdr = (f"{'group':<9} {'kp':>5} {'kd':>4} {'status':<12} {'side':<5} {'t50ms':>5} {'over':>5} {'static':>6} "
           + " ".join(f"{'g' + str(f):>5} {'lag' + str(f):>7}" for f in BANDS) + f" {'rgain':>5} {'d2':>5} {'temp':>4}")
    print(hdr)
    for r in sorted(recs, key=lambda r: (list(r["plan"]["groups"]).index(r["group"]), r["kp"], r["kd"], r["side"])):
        s = r["s"] or {}
        print(f"{r['group']:<9} {r['kp']:>5g} {r['kd']:>4g} {r['status']:<12} {r['side']:<5} "
              f"{fmt(s.get('t50'), '5.0f')} {fmt(s.get('over'), '5.2f')} {fmt(s.get('static'), '6.2f')} "
              + " ".join(f"{fmt(s.get(f'g{f}'), '5.2f')} {fmt(s.get(f'lag{f}'), '7.0f')}" for f in BANDS)
              + f" {fmt(s.get('resp_gain'), '5.2f')} {fmt(s.get('d2'), '5.2f')} {fmt(r['peak_temp'], '4.0f')}")


def propose(robot: list, max_over: float, config_gains: dict):
    print(f"\n=== Proposal per joint (robot data: stable, overshoot <= {max_over:.2f} on the middle steps, "
          f"highest min(L,R) gain at 2.5 Hz, lower kp on a tie)")
    by = defaultdict(dict)
    for r in robot:
        by[(r["group"], r["kp"], r["kd"])][r["side"]] = r
    groups = []
    for r in robot:
        if r["group"] not in groups:
            groups.append(r["group"])
    for g in groups:
        cands = []
        for (gg, kp, kd), sides in by.items():
            if gg != g or len(sides) < 2 or any(s["status"] != "ok" or s["s"] is None for s in sides.values()):
                continue
            ss = [s["s"] for s in sides.values()]
            if any(math.isnan(x["over"]) or x["over"] > max_over for x in ss):
                continue
            g25 = min(x["g2.5"] for x in ss)
            if math.isnan(g25):
                continue
            cands.append((-round(g25, 2), kp, kd, ss))
        cands.sort()
        jt = robot[[r["group"] for r in robot].index(g)]["plan"]["groups"][g]["joint"]
        base = config_gains.get(P.joint_name("left", jt))
        print(f"  {g:<9} (config {base[0]:g}/{base[1]:g})" if base else f"  {g}")
        if not cands:
            print("     no combination passes")
        for neg, kp, kd, ss in cands[:3]:
            print(f"     kp {kp:>5g} kd {kd:>4g}: gain@2.5Hz L/R {ss[0]['g2.5']:.2f}/{ss[1]['g2.5']:.2f}, "
                  f"lag {ss[0]['lag2.5']:.0f}/{ss[1]['lag2.5']:.0f} ms, overshoot {ss[0]['over']:.2f}/{ss[1]['over']:.2f}, "
                  f"static {ss[0]['static']:.2f}/{ss[1]['static']:.2f} deg")


def fit_sim(robot: list, sim: list):
    """Per robot (group, kp, kd, side): the sim setting with the smallest mismatch;
    then per group the setting that fits all ok combinations best."""
    def cost(a, b):
        terms = []
        for f in BANDS:
            if not math.isnan(a[f"g{f}"]) and not math.isnan(b[f"g{f}"]):
                terms += [((a[f"g{f}"] - b[f"g{f}"]) / 0.1) ** 2, ((a[f"lag{f}"] - b[f"lag{f}"]) / 30.0) ** 2]
        for k, sc in (("over", 0.1), ("static", 0.3), ("t50", 20.0)):
            if not math.isnan(a[k]) and not math.isnan(b[k]):
                terms.append(((a[k] - b[k]) / sc) ** 2)
        return float(np.mean(terms)) if terms else float("inf")

    sims = defaultdict(list)
    for s in sim:
        if s["s"] is not None:
            sims[(s["group"], s["kp"], s["kd"])].append(s)
    print("\n=== Sim fit: per robot combination the closest sim setting "
          "(stiffness scale x, damping scale x, delay ticks, dt/N[, joint friction][, roll armature][, viscous]); cost ~1 = within the tolerances")
    total = defaultdict(lambda: defaultdict(list))
    for r in sorted(robot, key=lambda r: (r["group"], r["kp"], r["kd"], r["side"])):
        if r["status"] != "ok" or r["s"] is None:
            continue
        cands = [(cost(r["s"], s["s"]), s) for s in sims.get((r["group"], r["kp"], r["kd"]), [])
                 if s["side"] == r["side"] and s["status"] == "ok"]
        if not cands:
            continue
        for c, s in cands:
            total[r["group"]][s["sim"]].append(c)
        c, s = min(cands, key=lambda x: x[0])
        print(f"  {r['group']:<9} kp {r['kp']:>5g} kd {r['kd']:>4g} {r['side']:<5}: best {s['sim']} cost {c:5.2f} | "
              f"robot g2.5 {r['s']['g2.5']:.2f} lag {r['s']['lag2.5']:.0f} over {r['s']['over']:.2f} | "
              f"sim g2.5 {s['s']['g2.5']:.2f} lag {s['s']['lag2.5']:.0f} over {s['s']['over']:.2f}")
    print("\n=== Sim fit per joint: the setting with the lowest mean cost over all robot combinations")
    for g, per in total.items():
        best = sorted(((float(np.mean(v)), k, len(v)) for k, v in per.items()), key=lambda x: x[0])[:3]
        print(f"  {g:<9} " + " | ".join(f"{k} mean cost {c:.2f} ({n} runs)" for c, k, n in best))
    unstable = sorted({(s["group"], s["kp"], s["kd"], s["sim"]) for s in sim if s["status"] == "sim-unstable"})
    if unstable:
        print("\n=== Sim runs with the torque at the actuator limit (numerically unstable at that dt):")
        for g, kp, kd, st in unstable:
            print(f"  {g:<9} kp {kp:g} kd {kd:g} sim {st}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("robot", nargs="*", help="joint_gain_test_*.csv (the .json next to it is read too)")
    ap.add_argument("--sim", nargs="*", default=[], help="joint_gain_test_sim_*.npz")
    ap.add_argument("--max-overshoot", type=float, default=0.15)
    ap.add_argument("--sim-table", action="store_true", help="also print the full table of every sim run")
    args = ap.parse_args()
    robot = [r for p in args.robot for r in load_robot(Path(p))]
    sim = [r for p in args.sim for r in load_sim(Path(p))]
    if not robot and not sim:
        sys.exit("give robot logs and/or --sim files")
    add_summary(robot)
    add_summary(sim)
    if robot:
        table(robot, "Robot")
        cfg = {}
        for p in args.robot:
            meta = Path(p).with_suffix(".json")
            if meta.exists():
                cfg.update({k: tuple(v) for k, v in json.loads(meta.read_text()).get("config_gains", {}).items()})
        propose(robot, args.max_overshoot, cfg)
    if sim and (args.sim_table or not robot):
        for key in sorted({s["sim"] for s in sim}):
            table([s for s in sim if s["sim"] == key], f"Sim {key} (stiffness x, damping x, delay, dt/N)")
    if robot and sim:
        fit_sim(robot, sim)


if __name__ == "__main__":
    main()
