#!/usr/bin/env python3
"""Floor probe on the robot (robot side of floor_probe_plan.py).

The robot stands on the floor at the walking rest pose (rope slack, as a
safety net) and plays scripted joint targets, no policy: side-to-side sway
(holds and a sine sweep), hip-yaw counter-rotation on both feet, and single
gait-library steps (in place at several sway amounts, turning, backwards)
with a double-support pause between them. floor_probe_sim.py plays the
identical targets in Isaac; analyze_floor_probe.py compares the two.

    python3 floor_probe_test.py --config robot_config_qmini_walk_stage13.json --dry-run
    python3 floor_probe_test.py --config robot_config_qmini_walk_stage13.json
    ... --tests sway_steps,sway_chirp            # a subset

Start the robot on its stand, as for a walking run (absolute calibration).
It moves to the rest pose; put it on the floor with the rope slack, then
confirm. While it runs:
  Enter   = skip the rest of the current test (back to the rest pose)
  Ctrl+C  = stop: motors released immediately
Safety: the deploy's joint-limit / step-limit / motor-error / temperature
checks on every send, and a tilt guard: past the plan's tilt_abort_deg (IMU
roll or pitch, after the mount correction) the targets ramp to the rest pose
and it asks before the next test.

Writes logs/floor_probe_<timestamp>.csv (one row per tick, the walking
control-loop column names for targets / angles / IMU, plus torques) and .log.
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import signal
import sys
import time
from pathlib import Path

import floor_probe_plan as FP


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="robot_config_qmini_walk_stage13.json",
                    help="robot config: ports, gains, limits, stand reference, IMU remap and mount correction")
    ap.add_argument("--plan", default=None, help="default: floor_probe_plan.json next to this script")
    ap.add_argument("--tests", default=None, help="comma-separated test names (default: all, in plan order)")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and checks, don't touch the motors")
    return ap.parse_args()


def check_limits(cfg, ticks) -> list:
    lim = {j.name: (j.min_deg, j.max_deg) for j in cfg.joints}
    bad = []
    for j in FP.JOINTS:
        lo = min(t[4][j] for t in ticks)
        hi = max(t[4][j] for t in ticks)
        jlo, jhi = lim[j]
        if (jlo is not None and lo < jlo + 1.0) or (jhi is not None and hi > jhi - 1.0):
            bad.append(f"{j}: targets {lo:+.1f}..{hi:+.1f} vs limits [{jlo}, {jhi}]")
    return bad


def main():
    args = parse_args()
    plan = FP.load_plan(args.plan)
    lib = FP.Library(plan.get("library") or FP.DEFAULT_LIBRARY)
    tests = FP.tests_in(plan, args.tests)
    ticks = FP.schedule(plan, lib, tests)
    rest = FP.rest_pose(lib)

    print(f"Plan {plan['_path']}, library {lib.path}")
    print("Rest pose (deg): " + "  ".join(f"{j} {v:+.1f}" for j, v in rest.items()))
    total = 0.0
    for name, sec, mx, mj, _rng in FP.summary(plan, ticks):
        total += sec
        print(f"  {name:<18} {sec:5.1f} s   largest target step per tick {mx:.1f} deg ({mj})")
    print(f"Total {total / 60:.1f} min of motion. Tilt guard {plan['tilt_abort_deg']:.0f} deg.")

    import robot_deploy as rd          # after the plan checks: pulls in torch and the motor SDK
    import imu_sensor
    from joint_gain_test import Rig, stdin_line_ready
    cfg = rd.RobotConfig.load(Path(args.config))
    bad = check_limits(cfg, ticks)
    if bad:
        print("\nJOINT LIMITS -- the plan would leave the config's limits:\n  " + "\n  ".join(bad))
        raise SystemExit(1)
    print("Joint limits: every target is inside the config's limits (1 deg margin).")
    print(f"IMU mount correction from the config: pitch {cfg.imu_mount_pitch_deg:+.2f}, roll {cfg.imu_mount_roll_deg:+.2f} deg")
    if args.dry_run:
        return

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = log_dir / f"floor_probe_{time.strftime('%Y%m%d_%H%M%S')}"
    logger = logging.getLogger("floor_probe")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in (logging.FileHandler(f"{stem}.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)

    rig = Rig(rd, cfg, plan, logger)
    imu = imu_sensor.ImuSensor(address=cfg.imu_i2c_address, axis_remap=cfg.imu_axis_remap or imu_sensor.AXIS_REMAP,
                               mount_pitch_deg=cfg.imu_mount_pitch_deg, mount_roll_deg=cfg.imu_mount_roll_deg)

    def on_signal(signum, frame):
        logger.warning("Signal %s -- stopping, motors are released.", signum)
        rig.stop = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    csv_file = open(f"{stem}.csv", "w", newline="")
    w = csv.writer(csv_file)
    w.writerow(["t_wall", "test", "label", "seg", "extra"]
               + [f"target_deg_{j}" for j in FP.JOINTS] + [f"actual_deg_{j}" for j in FP.JOINTS]
               + [f"vel_dps_{j}" for j in FP.JOINTS] + [f"tau_{j}" for j in FP.JOINTS]
               + [f"tau_out_{j}" for j in FP.JOINTS]
               + [f"obs_imu_gravity_{a}" for a in "xyz"] + [f"obs_imu_ang_vel_{a}" for a in "xyz"]
               + ["temp_max_c", "event"])
    tilt_lim = plan["tilt_abort_deg"]
    try:
        rig.calibrate()
        if cfg.imu_gyro_bias_calibration:            # robot still on its stand, motors limp
            imu.calibrate_gyro_bias(logger, max_std_dps=cfg.imu_gyro_bias_max_std_dps,
                                    fallback_dps=cfg.imu_gyro_bias_fallback_dps)
        if input("Robot on its stand? Enable motors and move to the rest pose? [y/N] ").strip().lower() != "y":
            logger.info("Declined, motors not enabled.")
            return
        rig.ramp(rig.read_pose_deg(), rest, 2.0, "rest pose")
        ans = rig.hold_until_enter(rest, "Rest pose reached. Put the robot on the floor (rope slack). Start the probe? [y/N] ")
        if ans != "y":
            logger.info("Declined at the rest pose.")
            return
        imu.reset_filter()
        for _ in range(25):                                # 0.5 s: let the filter settle on the floor
            t0 = time.perf_counter()
            rig.send(rest)
            imu.read_robot_frame()
            rig.tick(t0)
        logger.info("Log: %s.csv  (Enter = skip the rest of a test, Ctrl+C = stop and release)", stem)
        t_run0 = time.perf_counter()
        i = 0
        while i < len(ticks) and not rig.stop:
            name = ticks[i][0]
            logger.info("=== %s", name)
            event = ""
            while i < len(ticks) and ticks[i][0] == name and not rig.stop:
                test, label, seg, extra, targets = ticks[i]
                t0 = time.perf_counter()
                gravity, gyro = imu.read_robot_frame()
                roll = math.degrees(math.asin(max(-1.0, min(1.0, gravity[0]))))
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, gravity[1]))))
                readings = rig.send(targets)
                temps = [r.temperature for r in readings.values() if r.temperature is not None]
                w.writerow([f"{t0 - t_run0:.4f}", test, label, seg, "" if extra is None else f"{extra:.4f}"]
                           + [f"{targets[j]:.4f}" for j in FP.JOINTS]
                           + [f"{math.degrees(readings[j].output_pos_rad):.4f}" for j in FP.JOINTS]
                           + [f"{math.degrees(readings[j].output_vel_rad_s):.3f}" for j in FP.JOINTS]
                           + [f"{readings[j].torque_est_nm:.4f}" for j in FP.JOINTS]
                           + [f"{readings[j].torque_out_nm:.4f}" for j in FP.JOINTS]
                           + [f"{v:.6f}" for v in gravity] + [f"{v:.6f}" for v in gyro]
                           + [max(temps) if temps else "", event])
                event = ""
                if abs(roll) > tilt_lim or abs(pitch) > tilt_lim:
                    logger.warning("TILT GUARD in %s (%s): roll %+.1f pitch %+.1f deg -- back to the rest pose",
                                   name, label, roll, pitch)
                    rig.ramp(dict(rig.last_targets), rest, 1.0, "rest pose (tilt guard)")
                    ans = rig.hold_until_enter(rest, "Tilt guard. Robot standing again? Go on with the next test [y/N] ")
                    if ans != "y":
                        rig.stop = True
                    while i < len(ticks) and ticks[i][0] == name:
                        i += 1
                    break
                if stdin_line_ready():
                    sys.stdin.readline()
                    logger.info("Enter -- skipping the rest of %s", name)
                    rig.ramp(dict(rig.last_targets), rest, 1.0, "rest pose (skip)")
                    while i < len(ticks) and ticks[i][0] == name:
                        i += 1
                    break
                i += 1
                rig.tick(t0)
            csv_file.flush()
        if not rig.stop:
            ans = rig.hold_until_enter(rest, "Probe done. Holding the rest pose. Release the motors? [Y/n] ")
            logger.info("Done.")
    except rd.SafetyAbort as e:
        logger.error("SAFETY ABORT: %s", e)
    finally:
        rig.release()
        csv_file.close()
        logger.info("Motors released. Wrote %s.csv / .log", stem)


if __name__ == "__main__":
    main()
