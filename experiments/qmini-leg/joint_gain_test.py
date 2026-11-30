#!/usr/bin/env python3
"""Per-joint kp/kd test on the stand (robot side).

Lifts both legs to the plan's test pose (feet ~5 cm above the stand), then per
joint type (both legs together, the right one mirrored) and per kp/kd
combination of joint_gain_test_plan.json: settle, steps of 1/3/6 deg (hip roll
1/2/4) held 0.8 s, and a 0.5 -> 6 Hz log sine sweep. Everything else holds the
test pose at the robot config's gains. joint_gain_test_sim.py plays the same
schedule in Isaac; analyze_joint_gain_test.py compares the two and proposes
gains per joint.

    python3 joint_gain_test.py --dry-run                 # plan, duration, foot clearance, limit check; no motors
    python3 joint_gain_test.py                           # all groups (~20 min of motion)
    python3 joint_gain_test.py --groups ankle,knee       # a subset (split the test into sessions)

Robot on its stand, the same placement as for a walking run (absolute
calibration from the config's stand_pose_reference). While it runs:
  Enter   = skip the current kp/kd combination
  Ctrl+C  = stop: motors released immediately (the legs drop onto the stand)
Safety: the deploy's joint-limit / step-limit / motor-error / temperature
checks on every send; a chatter guard per hold (see the plan), a tracking
guard (a leg caught on the stand), and a pause above pause_temp_c until the
tested motors are back at resume_temp_c (Enter continues anyway).

Writes logs/joint_gain_test_<timestamp>.csv (one row per tick per tested
joint), .json (plan, config gains, status per combination) and .log.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import select
import signal
import sys
import time
from pathlib import Path

import joint_test_plan as P


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="robot_config_qmini_walk.json",
                    help="robot config: ports, limits, stand reference, and the gains of the joints not under test")
    ap.add_argument("--plan", default=None, help="default: joint_gain_test_plan.json next to this script")
    ap.add_argument("--groups", default=None, help="comma-separated plan groups (default: all, in plan order)")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and checks, don't touch the motors")
    return ap.parse_args()


def select_groups(plan: dict, arg: str | None) -> list:
    names = list(plan["groups"]) if not arg else [g.strip() for g in arg.split(",") if g.strip()]
    unknown = [g for g in names if g not in plan["groups"]]
    if unknown:
        raise SystemExit(f"unknown group(s) {unknown}; the plan has {list(plan['groups'])}")
    return names


def check_limits(cfg, plan: dict, groups: list) -> list:
    """Every target the test can send must be inside the config's joint limits
    (1 deg margin). Returns the violations."""
    pose = P.test_pose(plan)
    lim = {j.name: (j.min_deg, j.max_deg) for j in cfg.joints}
    bad = []
    envelope = {n: (v, v) for n, v in pose.items()}
    for g in groups:
        grp = plan["groups"][g]
        deltas = [t[5] for t in P.schedule(plan, grp)]
        for side in P.SIDES:
            n = P.joint_name(side, grp["joint"])
            vals = [pose[n] + P.MIRROR[side] * d for d in deltas]
            envelope[n] = (min(envelope[n][0], *vals), max(envelope[n][1], *vals))
    for n, (lo, hi) in envelope.items():
        jlo, jhi = lim[n]
        if (jlo is not None and lo < jlo + 1.0) or (jhi is not None and hi > jhi - 1.0):
            bad.append(f"{n}: test range {lo:+.1f}..{hi:+.1f} vs limits [{jlo}, {jhi}]")
    return bad


def print_plan(cfg, plan: dict, groups: list):
    pose = P.test_pose(plan)
    print(f"Plan {plan['_path']}")
    print("Test pose (deg): " + "  ".join(f"{n} {v:+.1f}" for n, v in pose.items()))
    total = 0.0
    print(f"\n{'group':<10} {'combos':>6} {'each':>7} {'total':>7}  {'foot clearance L/R':>19}  kp x kd (config gains)")
    for g in groups:
        grp = plan["groups"][g]
        cs = P.combos(grp)
        sec = P.combo_seconds(plan, grp)
        total += sec * len(cs)
        clr = P.clearance_cm(plan, grp)
        base = next(((j.kp, j.kd) for j in cfg.joints if j.name == P.joint_name("left", grp["joint"])), None)
        warn = "  <-- under 2 cm, check" if min(clr.values()) < 2.0 else ""
        print(f"{g:<10} {len(cs):>6} {sec:>6.1f}s {sec * len(cs) / 60:>6.1f}m  {clr['left']:>8.1f} / {clr['right']:.1f} cm"
              f"  {grp['kp']} x {grp['kd']} (config {base[0]:g}/{base[1]:g}){warn}")
    print(f"\nTotal motion ~{total / 60:.1f} min, plus pose moves and any temperature pauses.")


class Rig:
    """The robot's motor buses, driven tick by tick at the plan's control_dt."""

    def __init__(self, rd, cfg, plan, logger):
        self.rd, self.cfg, self.plan, self.log = rd, cfg, plan, logger
        by_port: dict = {}
        for j in cfg.joints:
            by_port.setdefault(j.port, []).append(j)
        self.buses = [rd.MotorBus(port, joints, logger) for port, joints in by_port.items()]
        self.joints = {j.name: j for j in cfg.joints}
        self.config_gains = {j.name: (j.kp, j.kd) for j in cfg.joints}
        self.dt = plan["control_dt"]
        self.stop = False
        self.last_targets: dict = {}
        self.last_readings: dict = {}

    def calibrate(self):
        ref = self.cfg.stand_pose_reference_data
        if self.cfg.stand_pose_reference and ref is None:
            raise SystemExit(f"{self.cfg.stand_pose_reference} does not exist -- record it with "
                             f"robot_deploy.py --record-stand-pose first.")
        for bus in self.buses:
            bus.calibrate_from_startup_position(ref.get("raw_deg") if ref else None)
        print(f"\n{'joint':<16} {'vs stand ref':>12}")
        for bus in self.buses:
            for name, meas, dev, _raw, _inv in bus.startup_rows():
                flag = "  <-- re-seat?" if dev is not None and abs(dev) > self.cfg.stand_pose_warn_deg else ""
                print(f"{name:<16} {(f'{dev:+.2f}' if dev is not None else 'relative'):>12}{flag}")
        print()

    def read_pose_deg(self) -> dict:
        out = {}
        for bus in self.buses:
            for j in bus.joints:
                out[j.name] = math.degrees(bus.read_motor(j).output_pos_rad)
        return out

    def set_gains(self, names, kp, kd):
        for n in names:
            self.joints[n].kp, self.joints[n].kd = kp, kd

    def restore_gains(self, names=None):
        for n in names or self.joints:
            self.joints[n].kp, self.joints[n].kd = self.config_gains[n]

    def send(self, targets_deg: dict) -> dict:
        rad = {n: math.radians(v) for n, v in targets_deg.items()}
        for bus in self.buses:
            bus.check_joint_limits(rad)
            bus.check_step_limits(rad, self.cfg.max_step_deg)
        readings = {}
        for bus in self.buses:
            readings.update(bus.send_targets(rad))
        self.rd.check_motor_safety(readings, self.cfg.motor_temp_limit_c)
        self.last_targets, self.last_readings = dict(targets_deg), readings
        return readings

    def tick(self, t_start: float):
        left = self.dt - (time.perf_counter() - t_start)
        if left > 0:
            time.sleep(left)

    def ramp(self, start: dict, goal: dict, seconds: float, label: str):
        biggest = max(abs(goal[n] - start[n]) for n in goal)
        steps = max(int(round(seconds / self.dt)), math.ceil(biggest / (0.5 * self.cfg.max_step_deg)), 1)
        self.log.info("Moving to the %s (%d steps, largest joint move %.1f deg)", label, steps, biggest)
        for k in range(1, steps + 1):
            if self.stop:
                return
            t0 = time.perf_counter()
            a = k / steps
            self.send({n: start[n] + a * (goal[n] - start[n]) for n in goal})
            self.tick(t0)

    def hold_until_enter(self, targets: dict, prompt: str, until=None) -> str | None:
        """Re-commands `targets` every tick until a line is typed (returned) or
        until() is true (returns None). Ctrl+C -> None with self.stop set."""
        print(prompt, end="", flush=True)
        while not self.stop:
            t0 = time.perf_counter()
            self.send(targets)
            if until is not None and until():
                print()
                return None
            if stdin_line_ready():
                return sys.stdin.readline().strip().lower()
            self.tick(t0)
        return None

    def release(self):
        for bus in self.buses:
            bus.release_all()


def stdin_line_ready() -> bool:
    if not sys.stdin.isatty():
        return False
    return bool(select.select([sys.stdin], [], [], 0)[0])


def temps(readings: dict, names) -> list:
    return [readings[n].temperature for n in names if n in readings and readings[n].temperature is not None]


def run_combo(rig: Rig, plan: dict, gname: str, grp: dict, ci: int, kp: float, kd: float, pose: dict,
              writer, t_run0: float) -> dict:
    names = [P.joint_name(s, grp["joint"]) for s in P.SIDES]
    sched = P.schedule(plan, grp)
    dt = plan["control_dt"]
    win = max(3, int(round(plan["chatter_window_s"] / dt)))
    max_dev = max(max(grp["step_levels_deg"]), grp["chirp_amp_deg"]) + plan["max_track_err_margin_deg"]
    hist = {n: [] for n in names}
    status, detail = "ok", ""
    peak_temp = 0.0
    rig.set_gains(names, kp, kd)
    for i, (seg, segi, level, freq, phase, d) in enumerate(sched):
        if rig.stop:
            status = "stopped"
            break
        if stdin_line_ready():
            sys.stdin.readline()
            status, detail = "skipped", "Enter"
            break
        t0 = time.perf_counter()
        targets = dict(pose)
        for side in P.SIDES:
            n = P.joint_name(side, grp["joint"])
            targets[n] = pose[n] + P.MIRROR[side] * d
        readings = rig.send(targets)
        t = t0 - t_run0
        for side, n in zip(P.SIDES, names):
            r = readings[n]
            act = math.degrees(r.output_pos_rad)
            writer.writerow([f"{t:.4f}", gname, ci, kp, kd, seg, segi,
                             "" if freq is None else f"{freq:.4f}", "" if phase is None else f"{phase:.5f}",
                             side, n, f"{pose[n]:.3f}", f"{targets[n]:.4f}", f"{act:.4f}",
                             f"{math.degrees(r.output_vel_rad_s):.3f}", f"{r.torque_est_nm:.4f}",
                             "" if r.temperature is None else r.temperature])
            if r.temperature is not None:
                peak_temp = max(peak_temp, r.temperature)
            if abs(act - targets[n]) > max_dev:
                status, detail = "tracking", f"{n} {act - targets[n]:+.1f} deg from its target (caught on the stand?)"
            hist[n].append(act)
        # chatter: at the end of every hold, over its last `win` ticks
        seg_end = i + 1 == len(sched) or sched[i + 1][1] != segi
        if seg != "chirp" and seg_end and status == "ok":
            for n in names:
                h = hist[n][-win:]
                d2 = sum(abs(h[k + 1] - 2 * h[k] + h[k - 1]) for k in range(1, len(h) - 1)) / max(1, len(h) - 2)
                if d2 > plan["chatter_d2_deg"]:
                    status, detail = "chatter", f"{n} mean |d2| {d2:.2f} deg in segment {segi} ({seg})"
        if seg_end:
            for n in names:
                hist[n].clear()
        if status != "ok":
            break
        rig.tick(t0)
    rig.restore_gains(names)
    if status in ("chatter", "tracking", "skipped") and not rig.stop:
        rig.ramp(dict(rig.last_targets), pose, 0.6, "test pose (config gains)")
    return {"group": gname, "combo": ci, "kp": kp, "kd": kd, "status": status, "detail": detail,
            "peak_temp_c": peak_temp}


def main():
    args = parse_args()
    plan = P.load_plan(args.plan)
    groups = select_groups(plan, args.groups)
    import robot_deploy as rd   # after the argument checks: pulls in torch and the motor SDK
    cfg = rd.RobotConfig.load(Path(args.config))
    if abs(cfg.control_dt - plan["control_dt"]) > 1e-9:
        print(f"note: config control_dt {cfg.control_dt} vs plan {plan['control_dt']} -- the plan's is used")
    print_plan(cfg, plan, groups)
    bad = check_limits(cfg, plan, groups)
    if bad:
        print("\nJOINT LIMITS -- the plan would leave the config's limits:\n  " + "\n  ".join(bad))
        raise SystemExit(1)
    print("Joint limits: every test target is inside the config's limits (1 deg margin).")
    if args.dry_run:
        return

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = log_dir / f"joint_gain_test_{stamp}"
    logger = logging.getLogger("joint_gain_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in (logging.FileHandler(f"{stem}.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)

    rig = Rig(rd, cfg, plan, logger)

    def on_signal(signum, frame):
        logger.warning("Signal %s -- stopping, motors are released.", signum)
        rig.stop = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    summary = {"plan": plan, "config": str(Path(args.config).resolve()), "groups": groups,
               "config_gains": {n: list(g) for n, g in rig.config_gains.items()},
               "source": "robot", "started": stamp, "combos": []}
    csv_file = open(f"{stem}.csv", "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["t", "group", "combo", "kp", "kd", "segment", "seg_idx", "freq_hz", "phase", "side", "joint",
                     "pose_deg", "target_deg", "actual_deg", "vel_dps", "tau", "temp_c"])
    pose = P.test_pose(plan)
    try:
        rig.calibrate()
        if input("Robot on its stand? Enable motors and lift both legs to the test pose? [y/N] ").strip().lower() != "y":
            logger.info("Declined, motors not enabled.")
            return
        rig.ramp(rig.read_pose_deg(), pose, plan["pose_move_s"], "test pose")
        answer = rig.hold_until_enter(pose, "Test pose reached. Both feet clear of the stand? Start the test [y/N] ")
        if answer != "y":
            logger.info("Declined at the test pose.")
            return
        logger.info("Log: %s.csv  (Enter = skip a combination, Ctrl+C = stop and release)", stem)
        t_run0 = time.perf_counter()
        for gname in groups:
            grp = plan["groups"][gname]
            names = [P.joint_name(s, grp["joint"]) for s in P.SIDES]
            unstable = []
            cs = P.combos(grp)
            logger.info("=== %s: %d combinations, %.0f s each", gname, len(cs), P.combo_seconds(plan, grp))
            for ci, (kp, kd) in enumerate(cs):
                if rig.stop:
                    break
                if P.skip_after_unstable(kp, kd, unstable):
                    logger.info("  %s kp %g kd %g: skipped (a softer-or-equal kp with more-or-equal kd chattered)",
                                gname, kp, kd)
                    summary["combos"].append({"group": gname, "combo": ci, "kp": kp, "kd": kd,
                                              "status": "skipped", "detail": "after chatter"})
                    continue
                hot = lambda: max(temps(rig.last_readings, names) or [0.0])
                if hot() >= plan["pause_temp_c"]:
                    logger.warning("  %s motors at %.0f C -- holding the test pose until %.0f C (Enter = continue now)",
                                   gname, hot(), plan["resume_temp_c"])
                    rig.hold_until_enter(pose, "  cooling... ", until=lambda: hot() <= plan["resume_temp_c"])
                    if rig.stop:
                        break
                res = run_combo(rig, plan, gname, grp, ci, kp, kd, pose, writer, t_run0)
                csv_file.flush()
                summary["combos"].append(res)
                logger.info("  %s %2d/%d kp %6g kd %5g: %-8s peak %.0f C %s", gname, ci + 1, len(cs), kp, kd,
                            res["status"], res["peak_temp_c"], res["detail"])
                if res["status"] == "chatter":
                    unstable.append((kp, kd))
        if not rig.stop:
            answer = rig.hold_until_enter(pose, "Test done. Lower the legs to the stand pose and release? [Y/n] ")
            if answer in (None, "", "y", "yes") and not rig.stop:
                rig.ramp(dict(rig.last_targets), {n: 0.0 for n in pose}, plan["pose_move_s"], "stand pose")
    except rd.SafetyAbort as e:
        logger.error("SAFETY ABORT: %s", e)
        summary["safety_abort"] = str(e)
    finally:
        rig.release()
        csv_file.close()
        summary["finished"] = time.strftime("%Y%m%d_%H%M%S")
        Path(f"{stem}.json").write_text(json.dumps(summary, indent=1) + "\n")
        logger.info("Motors released. Wrote %s.csv / .json / .log", stem)


if __name__ == "__main__":
    main()
