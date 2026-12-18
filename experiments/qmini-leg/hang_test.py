#!/usr/bin/env python3
"""Hang test on the robot: where is the real centre of mass?

The robot hangs freely from the carabiner in the top handle's ring, motors
holding a fixed leg pose. A freely hanging body settles with its whole centre
of mass straight below the hang point, so the body's pitch/roll while hanging
says where the CoM is relative to the ring. hang_predict.py computes the same
angles from the sim model's masses for the same poses; the difference between
the two is the real CoM's offset from the model's (and, with the leg-pose
changes, how far below the ring it sits).

    python3 hang_test.py --config robot_config_qmini_walk_stage13.json --dry-run
    python3 hang_test.py --config robot_config_qmini_walk_stage13.json

Flow: on its stand (motor calibration + gyro bias), enable and move to the
rest pose. Then lift it by the rope so the feet are off the ground and it
hangs freely; per pose it moves the legs, you steady it (no swinging, nothing
touching it), press Enter, it records --seconds of IMU / joint angles /
torques. Also read the digital level on the robot's top (front-back, and if
you can left-right) for each pose and type it in AS SHOWN, with its sign,
when asked (Enter = skip).
Ctrl+C = stop: motors released immediately -- keep the robot on the rope.

Writes logs/hang_test_<timestamp>.csv (per tick) and _summary.json (per pose:
IMU pitch/roll mean + std, joint angles, output-side torques, level reading).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path

import floor_probe_plan as FP

# leg poses: offsets (deg) on the walking rest pose. Left/right joints count
# in opposite directions, so +d on the left and -d on the right is the same
# physical motion on both legs.
POSES = {
    "rest": {},
    "hips_a": {"left_hip_pitch": +15.0, "right_hip_pitch": -15.0},
    "hips_b": {"left_hip_pitch": -15.0, "right_hip_pitch": +15.0},
    "knees": {"left_knee": +15.0, "right_knee": -15.0},
}


def parse_level(text, pos_words, neg_words):
    """'6.2 f' / '-6.2 hanging forward' / '0.2 left lowest' -> (value, raw text). The direction word
    decides the sign when present (the level's own sign depends on which way it is placed);
    without one the number is taken as typed."""
    import re
    if not text:
        return None, text
    m = re.search(r"[-+]?\d+(?:[.,]\d+)?", text)
    if not m:
        return None, text
    v = float(m.group(0).replace(",", "."))
    t = text.lower()
    if any(wd in t for wd in pos_words):
        v = abs(v)
    elif any(wd in t for wd in neg_words):
        v = -abs(v)
    return v, text


def pose_targets(rest: dict, name: str) -> dict:
    return {j: rest[j] + POSES[name].get(j, 0.0) for j in FP.JOINTS}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="robot_config_qmini_walk_stage13.json")
    ap.add_argument("--poses", default=",".join(POSES), help="comma-separated, from: " + ", ".join(POSES))
    ap.add_argument("--seconds", type=float, default=6.0, help="recording per pose")
    ap.add_argument("--tag", default="", help="added to the log names, e.g. 'weight_front'")
    ap.add_argument("--note", default="", help="free text stored in the summary (e.g. where an added weight sits)")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    lib = FP.Library(FP.DEFAULT_LIBRARY)
    rest = FP.rest_pose(lib)
    poses = [p.strip() for p in args.poses.split(",") if p.strip()]
    for p in poses:
        if p not in POSES:
            raise SystemExit(f"unknown pose {p!r}")
    import robot_deploy as rd
    import imu_sensor
    from joint_gain_test import Rig
    cfg = rd.RobotConfig.load(Path(args.config))
    lim = {j.name: (j.min_deg, j.max_deg) for j in cfg.joints}
    for p in poses:
        for j, v in pose_targets(rest, p).items():
            lo, hi = lim[j]
            if (lo is not None and v < lo + 1.0) or (hi is not None and v > hi - 1.0):
                raise SystemExit(f"pose {p}: {j} {v:+.1f} outside the config limits [{lo}, {hi}]")
        print(f"  {p:7s} " + "  ".join(f"{j} {v:+.1f}" for j, v in pose_targets(rest, p).items()))
    print(f"Joint limits OK. IMU mount correction: pitch {cfg.imu_mount_pitch_deg:+.2f} roll {cfg.imu_mount_roll_deg:+.2f}, "
          f"gyro bias calibration {'on' if cfg.imu_gyro_bias_calibration else 'off'}")
    if args.dry_run:
        return

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = log_dir / f"hang_test_{time.strftime('%Y%m%d_%H%M%S')}{'_' + args.tag if args.tag else ''}"
    logger = logging.getLogger("hang_test")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in (logging.FileHandler(f"{stem}.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)

    rig = Rig(rd, cfg, {"control_dt": 0.02}, logger)
    imu = imu_sensor.ImuSensor(address=cfg.imu_i2c_address, axis_remap=cfg.imu_axis_remap or imu_sensor.AXIS_REMAP,
                               mount_pitch_deg=cfg.imu_mount_pitch_deg, mount_roll_deg=cfg.imu_mount_roll_deg)

    def on_signal(signum, frame):
        logger.warning("Signal %s -- stopping, motors are released.", signum)
        rig.stop = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    csv_file = open(f"{stem}.csv", "w", newline="")
    w = csv.writer(csv_file)
    w.writerow(["t_wall", "pose"] + [f"target_deg_{j}" for j in FP.JOINTS] + [f"actual_deg_{j}" for j in FP.JOINTS]
               + [f"tau_out_{j}" for j in FP.JOINTS] + [f"obs_imu_gravity_{a}" for a in "xyz"]
               + [f"obs_imu_ang_vel_{a}" for a in "xyz"])
    summary = {"tag": args.tag, "note": args.note, "config": args.config, "imu_mount_pitch_deg": cfg.imu_mount_pitch_deg,
               "imu_mount_roll_deg": cfg.imu_mount_roll_deg, "rest": rest, "poses": {}}
    try:
        rig.calibrate()
        if cfg.imu_gyro_bias_calibration:            # robot still on its stand, motors limp
            summary["gyro_bias_dps"] = imu.calibrate_gyro_bias(
                logger, max_std_dps=cfg.imu_gyro_bias_max_std_dps, fallback_dps=cfg.imu_gyro_bias_fallback_dps)
        if input("Robot on its stand? Enable motors and move to the rest pose? [y/N] ").strip().lower() != "y":
            logger.info("Declined, motors not enabled.")
            return
        rig.ramp(rig.read_pose_deg(), rest, 2.0, "rest pose")
        ans = rig.hold_until_enter(rest, "Lift the robot by the rope so it hangs freely (feet off the ground). "
                                         "Ready? [y/N] ")
        if ans != "y":
            logger.info("Declined at the rest pose.")
            return
        t_run0 = time.perf_counter()
        current = rest
        for p in poses:
            if rig.stop:
                break
            goal = pose_targets(rest, p)
            rig.ramp(dict(current), goal, 2.0, f"pose {p}")
            current = goal
            imu.reset_filter()
            ans = rig.hold_until_enter(goal, f"[{p}] Steady the robot (hanging still, nothing touching it), "
                                             f"then Enter to record {args.seconds:.0f} s (s = skip): ",
                                       until=None)
            if rig.stop:
                break
            if ans == "s":
                logger.info("pose %s skipped", p)
                continue
            rows = []
            n = int(round(args.seconds / rig.dt))
            for _ in range(n):
                if rig.stop:
                    break
                t0 = time.perf_counter()
                readings = rig.send(goal)
                gravity, gyro = imu.read_robot_frame()
                act = [math.degrees(readings[j].output_pos_rad) for j in FP.JOINTS]
                tau = [readings[j].torque_out_nm for j in FP.JOINTS]
                w.writerow([f"{t0 - t_run0:.4f}", p] + [f"{goal[j]:.4f}" for j in FP.JOINTS] + [f"{v:.4f}" for v in act]
                           + [f"{v:.4f}" for v in tau] + [f"{v:.6f}" for v in gravity] + [f"{v:.6f}" for v in gyro])
                rows.append((act, tau, gravity))
                rig.tick(t0)
            csv_file.flush()
            if not rows:
                break
            half = rows[len(rows) // 3:]                    # skip the first third (filter settling)
            pitch = [math.degrees(math.asin(max(-1.0, min(1.0, r[2][1])))) for r in half]
            roll = [math.degrees(math.asin(max(-1.0, min(1.0, r[2][0])))) for r in half]
            mean = lambda v: sum(v) / len(v)
            std = lambda v: math.sqrt(mean([(x - mean(v)) ** 2 for x in v]))
            rec = {"pitch_deg": mean(pitch), "pitch_std": std(pitch), "roll_deg": mean(roll), "roll_std": std(roll),
                   "actual_deg": {j: mean([r[0][i] for r in half]) for i, j in enumerate(FP.JOINTS)},
                   "tau_out_nm": {j: mean([r[1][i] for r in half]) for i, j in enumerate(FP.JOINTS)}}
            logger.info("[%s] IMU pitch %+.2f (std %.2f)  roll %+.2f (std %.2f)  (+ = back / left)",
                        p, rec["pitch_deg"], rec["pitch_std"], rec["roll_deg"], rec["roll_std"])
            if max(rec["pitch_std"], rec["roll_std"]) > 1.0:
                logger.warning("[%s] it was still swinging (std > 1 deg) -- the mean is less reliable", p)
            lvl = rig.hold_until_enter(goal, f"[{p}] Digital level on top, front-back: the size and which way the "
                                             f"TOP tilts, e.g. '6.2 f' (front lower) or '4.1 b' (back lower); "
                                             f"Enter = skip: ")
            # + = top tilted back (the IMU's pitch convention)
            rec["level_top_pitch_back_deg"], rec["level_pitch_text"] = parse_level(
                lvl, ("b", "back", "rear"), ("f", "front", "forward"))
            lvl = rig.hold_until_enter(goal, f"[{p}] Level left-right: size and which side is LOWER, e.g. '0.2 l' "
                                             f"or '0.2 r'; Enter = skip: ")
            # + = left side lower (the IMU's roll convention)
            rec["level_roll_left_deg"], rec["level_roll_text"] = parse_level(
                lvl, ("l", "left"), ("r", "right"))
            logger.info("[%s] level: top %s deg (+ = back, typed %r), left-right %s deg (+ = left lower, typed %r)",
                        p, rec["level_top_pitch_back_deg"], rec["level_pitch_text"],
                        rec["level_roll_left_deg"], rec["level_roll_text"])
            summary["poses"][p] = rec
            Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
        if not rig.stop:
            rig.ramp(dict(current), rest, 2.0, "rest pose")
            rig.hold_until_enter(rest, "Done. Put the robot back on its stand, then Enter to release the motors: ")
    except rd.SafetyAbort as e:
        logger.error("SAFETY ABORT: %s", e)
    finally:
        rig.release()
        csv_file.close()
        Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
        logger.info("Motors released. Wrote %s.csv / _summary.json / .log", stem)


if __name__ == "__main__":
    main()
