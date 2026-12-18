#!/usr/bin/env python3
"""
robot_deploy.py

Sim-to-real deployment of an Isaac Lab / rsl_rl policy (QminiLegEnv, 10 joints:
hip yaw/roll/pitch, knee, ankle x left/right) onto real GO-M8010-6 motors via
Unitree's unitree_actuator_sdk, over one or more RS485 busses (see "MULTIPLE
SERIAL BUSSES" below). Joint count/order is NOT hardcoded here -- it's
whatever robot_config.json's "joints" list declares, cross-checked against
the policy's own joint_order at startup (see load_and_verify_policy()).

WHAT THIS SCRIPT DOES
----------------------
  1. Verifies the policy bundle (policy.pt + policy.meta.json) matches this
     script's expected observation/action layout AND the robot config you
     pass in (joint order, count) before anything moves.
  2. Connects to the motor bus, reads each motor's raw position, and uses
     that startup reading (+ a configurable per-joint offset) to calibrate
     "policy zero" for that joint. Prints a table of raw vs. calibrated
     degrees per joint and waits for you to confirm before enabling torque.
  3. Runs the control loop: build obs -> policy -> action -> joint targets,
     convert to motor (rotor-side, gear-ratio-scaled) commands, and send.
  4. Before every command, checks the requested step is <= --max-step-deg
     from the last commanded target, AND that every joint's target is
     within its configured [min_deg, max_deg] (if set). If any joint would
     move further in a single step, or outside its limits, it aborts
     immediately and releases (torque-off) ALL motors on ALL buses.
  5. After every motor read/command, checks each motor's error flag and
     temperature against `motor_temp_limit_c` (robot_config.json). Any
     motor error, or a temperature above the limit, triggers the same
     immediate release-all abort as a step/joint-limit violation.
  6. Releases all motors on normal exit, Ctrl+C, SIGTERM, or any unhandled
     exception (try/finally + signal handlers).
  7. Logs every control step (obs, raw policy action, joint targets, rotor
     commands, motor telemetry) to a CSV plus a human-readable event log.

MULTIPLE SERIAL BUSSES
-----------------------
Each joint in robot_config.json declares its own `port`. Joints sharing the
same port string are driven by one MotorBus/SerialPort; joints with
different ports get their own MotorBus, so a leg spread across two RS485
adapters (e.g. hip+knee on /dev/ttyUSB0, ankle on /dev/ttyUSB1) works with
no code changes -- just set each joint's `port` accordingly.

PER-JOINT GEAR RATIO
---------------------
Most joints use the bus's base gear ratio (queried from the SDK, or
DEFAULT_GEAR_RATIO_GO_M8010_6). A joint with a non-default reduction (e.g.
an extra belt/pulley stage) can set `extra_gear_ratio` in robot_config.json;
the joint's effective ratio becomes `extra_gear_ratio * base_gear_ratio`
(mirrors the Qmini firmware's `is_special ? Extra_Gear_Ratio * Gear_Ratio :
Gear_Ratio`). Omit it (defaults to 1.0) for normal joints.

WHAT YOU MUST ADAPT
--------------------
  - `default_pos_deg` on each joint in robot_config.json: the fixed pose the
    policy's action is a small offset from (see QminiLegEnv._apply_action).
    This must match training's default_joint_pos exactly, in degrees. This
    is NOT the same thing as the keyframes/MotionReference below -- it's a
    single fixed number per joint, not an animation.
  - `UNITREE_SDK_LIB_PATH`: point this at wherever you built
    unitree_actuator_sdk's `lib/` (contains the compiled python module).
  - `MotionReference`: this is a placeholder linear-interpolation
    reimplementation of the `MotionPlayer` used in training. It is NOT
    guaranteed to numerically match your actual MotionPlayer (which may use
    cubic/spline interpolation). Sim-to-real fidelity depends on this
    matching exactly -- compare outputs offline before trusting it live.
    If you can import your real MotionPlayer instead (e.g. it has no
    isaaclab/torch-tensor-only dependencies), do that instead.
  - Gear ratio: this script calls the SDK's `queryGearRatio()` if available
    and falls back to DEFAULT_GEAR_RATIO_GO_M8010_6 (6.33) otherwise --
    verify this against your motor's datasheet / SDK version.
  - The exact `unitree_actuator_sdk` Python API (class/attribute names)
    may differ slightly by SDK version. Everything SDK-specific is
    isolated in the `MotorBus` class below -- if imports/attributes don't
    match your installed SDK, that's the only class you should need to edit.

USAGE
-----
    python3 robot_deploy.py \
        --config robot_config_qmini_standing.json \
        --keyframes keyframes_standing_still.json \
        --policy ./deploy_bundle/policy.pt \
        --policy-meta ./deploy_bundle/policy.meta.json

(robot_config_qmini_standing.json is the current one to use -- it has
default_pos_deg set to the verified static standing-balance pose, matching
qmini.py's ArticulationCfg.InitialStateCfg.joint_pos and
keyframes_standing_still.json's keyframe-0. robot_config_qmini.json and the
_forward_slow/_left_strafe/_left_turn variants still have the OLDER
walking-gait default_pos_deg -- don't use those with a policy trained
against the standing pose, see load_and_verify_policy()'s default_pos_deg
check, which will refuse to run a mismatched pair if the policy's
meta.json declares it.)

Note: the serial port used to be a --port CLI flag. It's now set per joint
in robot_config.json (see "MULTIPLE SERIAL BUSSES" above), since a config
that's wrong for the robot you're pointing it at is exactly the kind of
mistake that should live in a reviewable file, not a shell history entry.

robot_config.json example (see robot_config_qmini.json for the full,
currently-in-use 10-joint config this robot actually runs with):
{
  "control_dt": 0.02,
  "max_step_deg": 15.0,
  "action_scale": 0.5,
  "motor_temp_limit_c": 55.0,
  "joints": [
    {"name": "left_hip_yaw",   "motor_id": 1, "port": "/dev/ttyUSB3", "invert": false, "kp": 55.0,  "kd": 2.0,  "default_pos_deg": 8.1526,  "min_deg": -45.0, "max_deg": 30.0},
    {"name": "left_hip_roll",  "motor_id": 1, "port": "/dev/ttyUSB2", "invert": false, "kp": 105.0, "kd": 18.0, "default_pos_deg": -0.1799, "min_deg": -15.0, "max_deg": 15.0, "extra_gear_ratio": 3.0},
    {"name": "left_hip_pitch", "motor_id": 0, "port": "/dev/ttyUSB1", "invert": true,  "kp": 75.0,  "kd": 2.0,  "default_pos_deg": 4.5092,  "min_deg": -50.0, "max_deg": 50.0},
    {"name": "left_knee",      "motor_id": 1, "port": "/dev/ttyUSB1", "invert": false, "kp": 45.0,  "kd": 2.0,  "default_pos_deg": 16.6821, "min_deg": -60.0, "max_deg": 50.0},
    {"name": "left_ankle",     "motor_id": 2, "port": "/dev/ttyUSB1", "invert": false, "kp": 30.0,  "kd": 2.0,  "default_pos_deg": 25.6964, "min_deg": -60.0, "max_deg": 40.0}
    ... and the mirrored right_* joints -- see robot_config_qmini.json for the full list
  ]
}
min_deg/max_deg are output-side degrees, optional per side (omit or set
null for "no limit" on that side) -- but leaving them unset means that
joint has NO joint-limit safety abort, so set them to your robot's actual
safe mechanical range before running for real.

NOTE ON default_pos_deg: this must exactly match the corresponding joint's
default_joint_pos in training (qmini.py's ArticulationCfg.InitialStateCfg.joint_pos,
converted rad -> deg). The policy's action is decoded as
default_pos_deg + action_scale * action -- if this drifts from what training
used, every commanded target on the real robot will be offset from what the
policy actually learned, even though the policy itself is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import select
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

import imu_sensor
import gamepad as gp
from walk_command import CommandTable, CommandInput, ReferenceGait

# ---------------------------------------------------------------------------
# unitree_actuator_sdk import
# ---------------------------------------------------------------------------
# Adjust this to wherever you built the SDK's python bindings
# (unitree_actuator_sdk/lib on Linux after `cmake .. && make`).
UNITREE_SDK_LIB_PATH = "./unitree_actuator_sdk/lib"
if UNITREE_SDK_LIB_PATH not in sys.path:
    sys.path.append(UNITREE_SDK_LIB_PATH)

try:
    from unitree_actuator_sdk import (  # type: ignore
        SerialPort,
        MotorCmd,
        MotorData,
        MotorType,
        MotorMode,
        queryMotorMode,
        queryGearRatio,
    )
    _SDK_AVAILABLE = True
except ImportError as e:  # pragma: no cover - depends on target machine
    _SDK_AVAILABLE = False
    _SDK_IMPORT_ERROR = e

DEFAULT_GEAR_RATIO_GO_M8010_6 = 6.33  # verify against queryGearRatio()/datasheet for your units

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

# A single reading-to-reading position jump bigger than this is treated as
# corrupted telemetry (dropped/garbled/timed-out serial reply leaving
# data.q/data.dq holding stale or uninitialized memory), not real motion.
#
# Deliberately NOT a velocity/time-normalized bound (e.g. "rad/s above
# velocity_limit"): real elapsed time between readings balloons exactly
# during the comms failures this check exists to catch (each timed-out
# motor adds ~15-20ms of wait), which would make a time-normalized bound
# *more* permissive right when it needs to be strictest. This bound is
# fixed regardless of how much wall-clock time actually elapsed.
#
# Calibrated well above legitimate motion: our own control loop never
# commands more than max_step_deg (see RobotConfig) away from the last
# target in a single step, so a healthy joint should never be found this
# far from its last reading, however long a stall lasted.
MAX_PLAUSIBLE_JOINT_JUMP_RAD = math.radians(60.0)

# *** TEMPORARY WORKAROUND -- remove once a retrained policy is deployed ***
# Joints listed here have the POLICY's action ignored entirely and are held
# at their fixed default_pose_rad anchor instead -- see Deployment.run().
# Added because a policy trained before qmini_leg_env.py's
# target_limit_penalty fix learned to command hip_roll targets beyond the
# real joint's physical limits (2026-08-16 SAFETY ABORT: right_hip_roll
# -18.18 deg, limits [-15,15] -- see that fix's commit/comment for why sim
# never taught it not to). Both hip_roll joints are frozen, not just the
# one that tripped: the policy learned a MIRRORED left/right roll strategy,
# so holding only one side at default while the other still acts on it
# risks a worse, inconsistent asymmetry rather than a safe fallback.
# left_hip_roll=0/right_hip_roll=0 (the default pose) is exactly the
# stance tune_stance_lean_isaaclab.py verified stable (worst_tilt=3.2deg)
# before any roll offset was ever introduced, so freezing here falls back
# to a known-good baseline, not an untested one.
FROZEN_JOINTS = {}  # "left_hip_roll", "right_hip_roll"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class JointConfig:
    name: str
    motor_id: int
    port: Optional[str] = None  # serial port this joint's motor is on, e.g. "/dev/ttyUSB0" (required)
    invert: bool = False
    kp: float = 20.0          # output-side stiffness
    kd: float = 0.5           # output-side damping
    offset_deg: float = 0.0   # extra manual offset added on top of the startup calibration reading
    default_pos_deg: float = 0.0
    # Fixed anchor pose this joint's action is a *small offset from* --
    # i.e. robot_cfg.action_scale * action + this. MUST match training's
    # default_joint_pos for this joint exactly (qmini.py's
    # ArticulationCfg.InitialStateCfg.joint_pos, converted to degrees,
    # currently the keyframe-0 pose -- NOT necessarily 0). This is a single
    # fixed number, unlike the --keyframes clip (the full animation, only
    # needed for --open-loop-ref / the obs motion_time phase signal, not
    # for reconstructing policy targets).
    min_deg: Optional[float] = None  # output-side lower limit; None = no limit enforced (unsafe -- set this!)
    max_deg: Optional[float] = None  # output-side upper limit; None = no limit enforced (unsafe -- set this!)
    extra_gear_ratio: float = 1.0
    # Multiplier on the bus's base gear ratio for joints with a non-standard
    # reduction (e.g. an extra belt stage): effective ratio = extra_gear_ratio
    # * base_gear_ratio. Leave at 1.0 for joints on the standard reduction.
    startup_offset_deg: float = 0.0
    # Added to default_pos_deg for the REST pose only: the --startup-pose
    # 'default' move and the soft-stop ramp (see Deployment.run()). The
    # policy's action anchor stays default_pos_deg -- that one must match
    # training. 2026-10-09: ankles 3 deg forward so the robot stands on its
    # own before the policy starts / after a soft stop. For RESIDUAL walking
    # bundles it is added to the bundle's gait reference stance instead (zero
    # command, phase 0), see robot_config_qmini_walk.json.


@dataclass
class RobotConfig:
    control_dt: float = 0.02
    max_step_deg: float = 5.0
    action_scale: float = 0.15
    motor_temp_limit_c: float = 55.0
    joints: list = field(default_factory=list)  # list[JointConfig]
    # IMU (see imu_sensor.py). None = that module's defaults
    # (DEFAULT_LSM6DSOX_ADDRESS / AXIS_REMAP). Living in robot_config.json
    # rather than hardcoded in imu_sensor.py keeps the same "wiring/
    # calibration mistakes belong in a reviewable file" philosophy as the
    # joints list above -- and lets --config alone fully describe a robot.
    imu_i2c_address: Optional[int] = None
    imu_axis_remap: Optional[list] = None  # [[chip_axis_index, sign], ...] for robot [X, Y, Z]
    # Mounting tilt correction, see imu_sensor.mount_correction_matrix:
    # degrees ADDED to the reported pitch (+ = back) and roll (+ = left).
    imu_mount_pitch_deg: float = 0.0
    imu_mount_roll_deg: float = 0.0
    # Gyro bias calibration at startup (2026-12-18, see
    # ImuSensor.calibrate_gyro_bias): measured with the robot still on its
    # stand during the motor calibration and subtracted from every read;
    # fallback (robot frame, deg/s) if it moved. Off = old behaviour.
    imu_gyro_bias_calibration: bool = False
    imu_gyro_bias_fallback_dps: Optional[list] = None
    imu_gyro_bias_max_std_dps: float = 0.5
    # Abort when the filtered body tilt (from vertical) exceeds this.
    max_tilt_deg: float = 40.0
    # Joint-limit CLAMP (2026-10-07): a policy target slightly past a
    # joint's [min_deg, max_deg] (the hardware limits) is clamped to
    # joint_limit_clamp_margin_deg INSIDE the limit instead of aborting --
    # the margin keeps the PD from pushing the joint into its end stop. A
    # target more than joint_limit_abort_excess_deg past the limit is left
    # as is, so check_joint_limits still aborts (that's a misbehaving
    # policy, not one grazing the edge). joint_limit_clamp_margin_deg null
    # in the JSON = old behaviour (abort on any violation).
    joint_limit_clamp_margin_deg: Optional[float] = 1.0
    joint_limit_abort_excess_deg: float = 5.0
    # ABSOLUTE CALIBRATION (2026-10-12). The GO-M8010 reports an absolute
    # rotor angle at power-on (single turn: the output-side reading is only
    # known modulo 360/gear_ratio deg = 56.9 deg, 19.0 deg for hip_roll with
    # its extra 3x stage). Across 118 startups on the stand the raw readings
    # repeat to ~0.3-0.8 deg std (outliers 3-5 deg) -- that spread is the
    # feet sitting differently in the stand, and the old calibration ("the
    # pose at power-on IS the zero pose") passed it straight into every
    # joint angle. stand_pose_reference names a JSON file (relative to the
    # robot config) with each joint's raw reading in a carefully placed
    # reference stand pose (--record-stand-pose writes it). With it, every
    # power-on measures the real joint angles: the turn ambiguity is
    # resolved by assuming the startup pose is within half a window of the
    # reference (+-28 deg, hip_roll +-9.5 deg). Re-record after any
    # reassembly that changes how a motor sits on its part.
    stand_pose_reference: Optional[str] = None
    stand_pose_reference_data: Optional[dict] = None
    stand_pose_warn_deg: float = 1.0

    @staticmethod
    def load(path: Path) -> "RobotConfig":
        raw = json.loads(path.read_text())
        joints = [JointConfig(**j) for j in raw["joints"]]
        for j in joints:
            if not j.port:
                raise ValueError(
                    f"Joint '{j.name}' is missing a 'port' in robot_config.json "
                    f"(e.g. \"/dev/ttyUSB0\") -- ports are configured per joint, "
                    f"not passed on the command line."
                )
            if j.min_deg is not None and j.max_deg is not None and j.min_deg >= j.max_deg:
                raise ValueError(
                    f"Joint '{j.name}': min_deg ({j.min_deg}) must be < max_deg ({j.max_deg})."
                )
        return RobotConfig(
            control_dt=raw.get("control_dt", 0.02),
            max_step_deg=raw.get("max_step_deg", 5.0),
            action_scale=raw.get("action_scale", 0.15),
            motor_temp_limit_c=raw.get("motor_temp_limit_c", 55.0),
            joints=joints,
            imu_i2c_address=raw.get("imu_i2c_address"),
            imu_axis_remap=raw.get("imu_axis_remap"),
            imu_mount_pitch_deg=raw.get("imu_mount_pitch_deg", 0.0),
            imu_mount_roll_deg=raw.get("imu_mount_roll_deg", 0.0),
            imu_gyro_bias_calibration=raw.get("imu_gyro_bias_calibration", False),
            imu_gyro_bias_fallback_dps=raw.get("imu_gyro_bias_fallback_dps"),
            imu_gyro_bias_max_std_dps=raw.get("imu_gyro_bias_max_std_dps", 0.5),
            max_tilt_deg=raw.get("max_tilt_deg", 40.0),
            joint_limit_clamp_margin_deg=raw.get("joint_limit_clamp_margin_deg", 1.0),
            joint_limit_abort_excess_deg=raw.get("joint_limit_abort_excess_deg", 5.0),
            stand_pose_reference=(
                str((path.parent / raw["stand_pose_reference"]).resolve())
                if raw.get("stand_pose_reference") else None
            ),
            stand_pose_reference_data=(
                json.loads((path.parent / raw["stand_pose_reference"]).read_text())
                if raw.get("stand_pose_reference") and (path.parent / raw["stand_pose_reference"]).exists()
                else None
            ),
            stand_pose_warn_deg=raw.get("stand_pose_warn_deg", 1.0),
        )

    @property
    def joint_names(self):
        return [j.name for j in self.joints]


# ---------------------------------------------------------------------------
# Policy metadata verification
# ---------------------------------------------------------------------------

class PolicyMismatchError(RuntimeError):
    pass


def check_joint_gains(meta: dict, robot_cfg: RobotConfig, logger: logging.Logger,
                      allow_mismatch: bool = False) -> None:
    """The robot config's kp/kd must equal the gains the policy was TRAINED with
    (2026-12-01). A policy's corrections are sized for how far and how fast the
    joints follow: the stage-12 policy run on the stage-13 sim (2-4x stiffer
    joints) over-corrects and falls 7.2x per robot-minute, and the 2026-10-05
    test of higher deploy gains without a retrain leaned the robot back. Nothing
    but the config file name used to stop that combination.
    export_policy_for_deployment.py writes meta["joint_gains"] from the run's
    params/env.yaml -- output-side kp/kd, the same units as robot_config.json.
    Bundles exported before this have no joint_gains: warn only."""
    trained = (meta.get("joint_gains") or {}).get("joints")
    if not trained:
        logger.warning(
            "Policy metadata has no joint_gains (exported before 2026-12-01): can't "
            "check the robot config's kp/kd against training. Make sure --config "
            "matches the stage this bundle was trained in.")
        return
    bad = []
    for joint in robot_cfg.joints:
        want = trained.get(joint.name)
        if want is None:
            bad.append(f"{joint.name}: not in the policy's joint_gains")
            continue
        for key, have in (("kp", joint.kp), ("kd", joint.kd)):
            if want.get(key) is None or abs(have - want[key]) > 1e-6 * max(1.0, abs(want[key])):
                bad.append(f"{joint.name} {key} {have:g} (trained {want.get(key)})")
    if not bad:
        logger.info("Joint gains match training (%s)", ", ".join(
            f"{j.name} {j.kp:g}/{j.kd:g}" for j in robot_cfg.joints if j.name.startswith("left_")))
        return
    msg = ("Robot config kp/kd differ from the gains this policy was trained with:\n  "
           + "\n  ".join(bad)
           + "\nUse the robot config of the stage this bundle came from "
             "(stage 13+: robot_config_qmini_walk_stage13.json, stage <=12: robot_config_qmini_walk.json).")
    if allow_mismatch:
        logger.warning("%s\n--allow-gain-mismatch set: running anyway.", msg)
        return
    raise PolicyMismatchError(msg + "\n(--allow-gain-mismatch overrides this for a deliberate gain test.)")


def load_and_verify_policy(
    policy_path: Path, meta_path: Path, robot_cfg: RobotConfig, logger: logging.Logger,
    action_smoothing: float | None = None,
    allow_gain_mismatch: bool = False,
):
    """
    Loads the TorchScript policy and cross-checks its metadata sidecar
    against both the file's actual hash and this robot's config, so a
    stale/wrong/incompatible policy can't silently get run on the robot.
    """
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Policy metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text())

    n_joints = len(robot_cfg.joints)
    expected_action_dim = n_joints
    # joint_pos (n_joints) + joint_vel (n_joints) + 3 IMU projected-gravity
    # + 3 IMU angular velocity + sin(phase)/cos(phase) (+2) -- matches
    # QminiLegEnv._get_observations exactly (NOT a per-joint motion_ref:
    # that term is computed but never appended there, see the
    # commented-out `# reference,` line). RE-ADOPTED 2026-09-08, back OUT
    # of the raw motion_time scalar (+1) used since the 2026-09-07 revert
    # -- see observation_space's comment in qmini_leg_env.py for the full
    # story. Short version: sin/cos fixes a real hardware phase-
    # discontinuity landmine, and the reason no training run under it had
    # found genuine stepping turned out to be an unrelated reward-shape
    # regression (tracking_linear_penalty_weight), not the encoding itself
    # -- confirmed by finding genuine stepping again under the RAW scalar
    # once that was fixed. Now re-adopting sin/cos on top of the corrected
    # reward config.
    expected_obs_dim = n_joints * 2 + 6 + 2
    # Walking bundles (export_policy_for_deployment.py --gait-library) also
    # observe the command (vx, vy, wz) -- see walk_command.py.
    if meta.get("command"):
        expected_obs_dim += 3

    if meta.get("action_dim") != expected_action_dim:
        raise PolicyMismatchError(
            f"Policy action_dim={meta.get('action_dim')} does not match "
            f"robot config's {expected_action_dim} joints."
        )
    if meta.get("obs_dim") != expected_obs_dim:
        raise PolicyMismatchError(
            f"Policy obs_dim={meta.get('obs_dim')} does not match expected "
            f"{expected_obs_dim} (2 * {n_joints} joints [pos+vel] + 6 IMU "
            f"[gravity xyz + ang_vel xyz] + 2 sin/cos phase terms"
            f"{' + 3 command terms' if meta.get('command') else ''})."
        )
    # NOTE: this is a SET comparison, not an order comparison. robot_cfg's
    # joint order is whatever's convenient to read/wire physically (e.g.
    # grouped by leg); meta["joint_order"] is the order the policy actually
    # produces actions in (e.g. Isaac Lab's articulation order, which
    # interleaves left/right and will generally NOT match robot_cfg's
    # order). Deployment builds every obs/action array by walking
    # meta["joint_order"] and looking joints up by NAME -- never by
    # position against robot_cfg.joints -- specifically so this mismatch
    # (a real bug caught during the 3->10 joint migration: a naive
    # positional zip between the two orders would have silently swapped
    # which motor got which command) can't reoccur regardless of how
    # robot_cfg.json happens to list its joints.
    policy_joint_order = list(meta.get("joint_order", []))
    if len(policy_joint_order) != len(set(policy_joint_order)):
        raise PolicyMismatchError(
            f"Policy joint_order={policy_joint_order} contains duplicate names."
        )
    if set(policy_joint_order) != set(robot_cfg.joint_names):
        raise PolicyMismatchError(
            f"Policy joint_order={policy_joint_order} does not reference the "
            f"same set of joints as robot config {robot_cfg.joint_names} "
            f"(order may differ, but every joint name must appear in both)."
        )
    if abs(meta.get("action_scale", robot_cfg.action_scale) - robot_cfg.action_scale) > 1e-9:
        # The policy's own metadata wins (2026-10-13): the walking policies
        # use 0.25 (residual actions) while robot configs carry the
        # step-in-place 0.5 -- the config value would double every correction.
        logger.warning(
            "Policy metadata action_scale (%.4f) differs from robot config "
            "action_scale (%.4f) -- using the POLICY's value.",
            meta.get("action_scale"), robot_cfg.action_scale,
        )
        robot_cfg.action_scale = float(meta["action_scale"])

    # action_smoothing (the EMA low-pass on decoded targets -- see
    # qmini_leg_env.py's cfg.action_smoothing) now trains as a permanent
    # part of the sim dynamics, not just an optional deploy-side
    # diagnostic. Unlike action_scale/default_pos_deg (which only offset
    # targets if wrong), a --action-smoothing value that doesn't match
    # training changes the actual DYNAMICS the policy has to control --
    # more smoothing than it trained with makes it sluggish/laggy, less
    # (or none) leaves it fighting whatever oscillation this was meant to
    # damp in the first place. meta may not have this field (older
    # exported policies, from before this existed) -- skip the check then
    # rather than compare against a value that was never trained either way.
    meta_smoothing = meta.get("action_smoothing")
    if meta_smoothing is not None and action_smoothing is not None:
        if abs(meta_smoothing - action_smoothing) > 1e-9:
            logger.warning(
                "Policy metadata action_smoothing (%.4f) differs from "
                "--action-smoothing (%.4f) -- this changes the actual control "
                "dynamics the policy trained against, not just a target offset. "
                "Set --action-smoothing to match unless you have a specific "
                "reason not to.",
                meta_smoothing, action_smoothing,
            )

    # default_pos_deg is the anchor pose actions are decoded relative to
    # (see JointConfig / Deployment.run()). A mismatch here doesn't crash
    # anything -- it silently offsets every commanded target from what the
    # policy actually learned, so check it like action_scale above whenever
    # the sidecar declares it. Meta files without this field (older
    # bundles) just skip the check.
    meta_default_pose = meta.get("default_pos_deg")
    if meta_default_pose is not None:
        for joint in robot_cfg.joints:
            expected = meta_default_pose.get(joint.name)
            if expected is None:
                continue
            if abs(expected - joint.default_pos_deg) > 0.5:
                raise PolicyMismatchError(
                    f"robot_config.json default_pos_deg for '{joint.name}' "
                    f"({joint.default_pos_deg:.3f} deg) differs from the policy "
                    f"metadata's expected value ({expected:.3f} deg) by more than "
                    f"0.5 deg. This anchor pose must match training's "
                    f"default_joint_pos or every commanded target will be offset."
                )

    check_joint_gains(meta, robot_cfg, logger, allow_gain_mismatch)

    policy = torch.jit.load(str(policy_path), map_location="cpu")
    policy.eval()

    # Dummy forward pass shape check -- catches architecture mismatches that
    # a hand-edited metadata file wouldn't catch.
    with torch.no_grad():
        dummy_obs = torch.zeros(1, expected_obs_dim)
        dummy_out = policy(dummy_obs)
        if dummy_out.shape[-1] != expected_action_dim:
            raise PolicyMismatchError(
                f"Policy forward pass produced output dim {dummy_out.shape[-1]}, "
                f"expected {expected_action_dim}."
            )

    logger.info("Policy verified OK: joints=%s, obs_dim=%d, action_dim=%d",
                meta["joint_order"], expected_obs_dim, expected_action_dim)
    return policy, meta


# ---------------------------------------------------------------------------
# Motion reference (placeholder -- see module docstring warning above)
# ---------------------------------------------------------------------------

class MotionReference:
    """
    Linear-interpolation replica of the keyframe motion used in training.
    ONLY matches training exactly if MotionPlayer also used linear
    interpolation between keyframes. Verify offline before trusting this.
    """

    def __init__(self, keyframes_deg, degrees: bool = True):
        self.times = [t for t, _ in keyframes_deg]
        vals = [v for _, v in keyframes_deg]
        self.values_rad = [
            [math.radians(x) if degrees else x for x in v] for v in vals
        ]
        self.length = self.times[-1]  # assumes first/last keyframe match, i.e. a closed loop

    @classmethod
    def from_json(cls, path: Path, n_joints: Optional[int] = None) -> "MotionReference":
        """Load keyframes from a shared keyframes.json (e.g.
        keyframes_forward_slow_all_joints_4x.json). If `n_joints` is given,
        checks every frame has exactly that many values -- a clip built for
        the wrong joint count would otherwise only surface as a much more
        confusing IndexError deep in the control loop (--open-loop-ref) or
        _startup_pose_targets()."""
        raw = json.loads(Path(path).read_text())
        keyframes = raw["keyframes"]
        if n_joints is not None:
            for t, pose in keyframes:
                if len(pose) != n_joints:
                    raise ValueError(
                        f"{path} has a keyframe at t={t} with {len(pose)} "
                        f"joint values, but robot_config.json declares "
                        f"{n_joints} joints. This clip was very likely built "
                        f"for a different robot/joint-count -- check "
                        f"joint_order in the file before using it."
                    )
        return cls(keyframes, degrees=raw.get("degrees", True))

    def sample(self, t: float):
        t = t % self.length
        for i in range(len(self.times) - 1):
            t0, t1 = self.times[i], self.times[i + 1]
            if t0 <= t <= t1:
                alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                v0, v1 = self.values_rad[i], self.values_rad[i + 1]
                return [a + alpha * (b - a) for a, b in zip(v0, v1)]
        return self.values_rad[-1]



# ---------------------------------------------------------------------------
# Motor bus -- all unitree_actuator_sdk-specific code lives here
# ---------------------------------------------------------------------------

@dataclass
class MotorReading:
    joint_name: str
    output_pos_rad: float   # calibrated, direction-corrected, output-side
    output_vel_rad_s: float
    raw_rotor_pos_rad: float
    torque_est_nm: float    # the motor's own estimate, ROTOR side, motor direction (raw SDK tau)
    temperature: Optional[float] = None
    error_flag: Optional[int] = None
    # torque_est_nm on the OUTPUT side in the policy/sim joint convention
    # (x gear ratio x direction, like the angles) -- comparable with the
    # sim's applied_torque (2026-12-18: the raw value was ~5-6x smaller
    # than the sim's and sign-flipped on some joints).
    torque_out_nm: float = float("nan")


class SafetyAbort(Exception):
    """Base class for any condition that requires immediately releasing
    (torque-off) every motor on every bus and aborting -- step-limit
    violations, joint-limit violations, motor errors, over-temperature, and
    corrupted telemetry all raise a subclass of this."""


class TelemetryFaultError(SafetyAbort):
    """Raised when a motor reading implies physically impossible motion --
    almost always a dropped/garbled/timed-out serial reply being silently
    treated as valid telemetry, not a real jump. Handled the same way as
    StepLimitExceeded: caller releases all motors and aborts, since once one
    reading is untrustworthy there's no safe basis for the next command."""
    def __init__(self, joint_name: str, last_pos_rad: float, new_pos_rad: float):
        self.joint_name = joint_name
        jump_deg = math.degrees(abs(new_pos_rad - last_pos_rad))
        super().__init__(
            f"Motor '{joint_name}' reading jumped {jump_deg:.2f} deg "
            f"(from {math.degrees(last_pos_rad):.2f} to {math.degrees(new_pos_rad):.2f} deg) "
            f"in a single reading -- physically implausible, treating as a "
            f"dropped/corrupted serial reply rather than real motion. Check "
            f"motor power, cabling, and bus timing/framing."
        )


class MotorBus:
    def __init__(self, port: str, joints: list, logger: logging.Logger):
        if not _SDK_AVAILABLE:
            raise RuntimeError(
                f"unitree_actuator_sdk could not be imported ({_SDK_IMPORT_ERROR}). "
                f"Check UNITREE_SDK_LIB_PATH at the top of this file."
            )
        self.logger = logger
        self.port = port
        self.joints: list[JointConfig] = joints
        self.serial = SerialPort(port)

        self.motor_type = MotorType.GO_M8010_6
        try:
            base_gear_ratio = queryGearRatio(self.motor_type)
        except Exception:
            self.logger.warning(
                "queryGearRatio() unavailable/failed, falling back to "
                "DEFAULT_GEAR_RATIO_GO_M8010_6=%.3f -- verify this!",
                DEFAULT_GEAR_RATIO_GO_M8010_6,
            )
            base_gear_ratio = DEFAULT_GEAR_RATIO_GO_M8010_6

        # Per-joint effective gear ratio: joints with a non-default
        # extra_gear_ratio (see JointConfig) get base_gear_ratio scaled by
        # it; joints left at the default (1.0) just use base_gear_ratio.
        self.gear_ratio = {j.name: base_gear_ratio * j.extra_gear_ratio for j in self.joints}

        self._motor_mode = queryMotorMode(self.motor_type, MotorMode.FOC)

        # calibration offsets, filled in by calibrate_from_startup_position()
        self.zero_offset_rotor_rad = {j.name: 0.0 for j in self.joints}
        self.last_commanded_output_rad = {j.name: None for j in self.joints}
        # absolute calibration only: how far each joint was from the recorded
        # reference stand pose at power-on (deg), None in relative mode
        self.stand_deviation_deg = {j.name: None for j in self.joints}

        # last known-GOOD reading per joint (distinct from
        # last_commanded_output_rad, which tracks what we asked for, not
        # what we last confirmed) -- used by _validate_reading() to catch
        # corrupted telemetry from failed serial transactions.
        self._last_valid_output_rad = {j.name: None for j in self.joints}

    def _validate_reading(self, joint: JointConfig, output_pos_rad: float) -> None:
        """Raises TelemetryFaultError if output_pos_rad jumped further from
        this joint's last known-good reading than MAX_PLAUSIBLE_JOINT_JUMP_RAD
        allows. Silently accepts (and records as the new known-good reading)
        if there's no prior reading yet or the jump is plausible."""
        last_pos = self._last_valid_output_rad[joint.name]
        if last_pos is not None:
            if abs(output_pos_rad - last_pos) > MAX_PLAUSIBLE_JOINT_JUMP_RAD:
                raise TelemetryFaultError(joint.name, last_pos, output_pos_rad)
        self._last_valid_output_rad[joint.name] = output_pos_rad

    def _direction(self, joint: JointConfig) -> float:
        return -1.0 if joint.invert else 1.0

    def read_motor(self, joint: JointConfig) -> MotorReading:
        cmd = MotorCmd()
        data = MotorData()
        cmd.motorType = self.motor_type
        data.motorType = self.motor_type
        cmd.mode = self._motor_mode
        cmd.id = joint.motor_id
        # zero gains / feedforward torque -> pure read, motor stays wherever
        # it already is (this is also used to "ping" the motor for telemetry
        # without commanding any motion).
        cmd.kp = 0.0
        cmd.kd = 0.0
        cmd.q = 0.0
        cmd.dq = 0.0
        cmd.tau = 0.0
        self.serial.sendRecv(cmd, data)

        gear_ratio = self.gear_ratio[joint.name]
        raw_rotor_pos = data.q
        raw_rotor_vel = data.dq
        output_pos = (raw_rotor_pos / gear_ratio) * self._direction(joint)
        output_vel = (raw_rotor_vel / gear_ratio) * self._direction(joint)
        output_pos_calibrated = output_pos - self.zero_offset_rotor_rad[joint.name]

        self._validate_reading(joint, output_pos_calibrated)

        return MotorReading(
            joint_name=joint.name,
            output_pos_rad=output_pos_calibrated,
            output_vel_rad_s=output_vel,
            raw_rotor_pos_rad=raw_rotor_pos,
            torque_est_nm=getattr(data, "tau", 0.0),
            temperature=getattr(data, "temp", None),
            error_flag=getattr(data, "merror", None),
            torque_out_nm=getattr(data, "tau", 0.0) * gear_ratio * self._direction(joint),
        )

    def wrap_window_deg(self, joint: JointConfig) -> float:
        """Output-side degrees per rotor turn: the power-on reading is only
        known modulo this (see RobotConfig.stand_pose_reference)."""
        return 360.0 / self.gear_ratio[joint.name]

    def read_raw_output_deg(self, joint: JointConfig, samples: int = 1) -> float:
        """Uncalibrated output-side reading (direction-corrected, gear-divided)
        in degrees, averaged over `samples` pure reads (kp=kd=0: the motor
        stays limp -- only call this before torque is enabled)."""
        vals = []
        for _ in range(samples):
            r = self.read_motor(joint)
            vals.append(math.degrees((r.raw_rotor_pos_rad / self.gear_ratio[joint.name]) * self._direction(joint)))
        # average as offsets from the first sample so a reading exactly on the
        # rotor wrap can't average to the middle of the window
        w = self.wrap_window_deg(joint)
        return vals[0] + sum(((v - vals[0] + w / 2) % w) - w / 2 for v in vals) / len(vals)

    def calibrate_from_startup_position(self, reference: Optional[dict] = None):
        """
        Sets each joint's "policy zero" (plus any manual offset_deg). Relative
        (no reference): the current reading IS the zero -- the robot must be
        resting exactly in its intended zero pose. Absolute (`reference` =
        raw_deg dict from the stand_pose_reference file): the zero is the
        recorded reference reading, so the current pose is measured, not
        assumed (see RobotConfig.stand_pose_reference). Call once at startup.
        """
        for joint in self.joints:
            cmd = MotorCmd()
            data = MotorData()
            cmd.motorType = self.motor_type
            data.motorType = self.motor_type
            cmd.mode = self._motor_mode
            cmd.id = joint.motor_id
            cmd.kp = 0.0
            cmd.kd = 0.0
            cmd.q = 0.0
            cmd.dq = 0.0
            cmd.tau = 0.0
            self.serial.sendRecv(cmd, data)

            raw_output_pos = (data.q / self.gear_ratio[joint.name]) * self._direction(joint)
            ref = reference.get(joint.name) if reference else None
            if ref is None:
                # relative: the pose at power-on IS the zero pose
                zero_raw = raw_output_pos
                self.stand_deviation_deg[joint.name] = None
            else:
                # absolute: zero = the recorded reference reading, moved by
                # whole rotor turns into the same turn as this power-on's
                # reading (the motor's q is continuous from here on)
                w = math.radians(self.wrap_window_deg(joint))
                dev = ((raw_output_pos - math.radians(ref)) + w / 2) % w - w / 2
                zero_raw = raw_output_pos - dev
                self.stand_deviation_deg[joint.name] = math.degrees(dev)
            offset = zero_raw + math.radians(joint.offset_deg)
            self.zero_offset_rotor_rad[joint.name] = offset

            output_pos_calibrated = raw_output_pos - self.zero_offset_rotor_rad[joint.name]
            self.last_commanded_output_rad[joint.name] = output_pos_calibrated

    def startup_rows(self) -> list:
        """(joint, measured_deg, vs_reference_deg or None, raw_deg, invert) per
        joint, for Deployment.print_startup_table()."""
        rows = []
        for joint in self.joints:
            r = self.read_motor(joint)
            raw_deg = math.degrees((r.raw_rotor_pos_rad / self.gear_ratio[joint.name]) * self._direction(joint))
            rows.append((joint.name, math.degrees(r.output_pos_rad), self.stand_deviation_deg[joint.name],
                         raw_deg, joint.invert))
        return rows

    def check_joint_limits(self, target_output_rad: dict):
        """Raises JointLimitExceeded if any joint's target falls outside its
        configured [min_deg, max_deg] (joints with a limit left as None are
        unconstrained on that side)."""
        violations = []
        for joint in self.joints:
            target_deg = math.degrees(target_output_rad[joint.name])
            lo, hi = joint.min_deg, joint.max_deg
            if (lo is not None and target_deg < lo) or (hi is not None and target_deg > hi):
                violations.append((joint.name, target_deg, lo, hi))
        if violations:
            raise JointLimitExceeded(violations)

    def check_step_limits(self, target_output_rad: dict, max_step_deg: float):
        """Raises StepLimitExceeded if any joint's target differs from its
        last commanded target by more than max_step_deg."""
        max_step_rad = math.radians(max_step_deg)
        violations = []
        for joint in self.joints:
            target = target_output_rad[joint.name]
            last = self.last_commanded_output_rad[joint.name]
            if last is not None and abs(target - last) > max_step_rad:
                violations.append((joint.name, math.degrees(target - last)))
        if violations:
            raise StepLimitExceeded(violations)

    def send_targets(self, target_output_rad: dict):
        """
        Sends position targets to all motors on the bus. Does NOT validate
        the targets -- callers must call check_joint_limits() and
        check_step_limits() (or Deployment's helpers, which do both across
        all buses) first, before sending anything to any bus.
        """
        readings = {}
        for joint in self.joints:
            target = target_output_rad[joint.name]
            direction = self._direction(joint)
            gear_ratio = self.gear_ratio[joint.name]

            # convert calibrated output-side target back to raw rotor units
            uncalibrated_output = target + self.zero_offset_rotor_rad[joint.name]
            rotor_target = (uncalibrated_output * direction) * gear_ratio

            kp_rotor = joint.kp / (gear_ratio * gear_ratio)
            kd_rotor = joint.kd / (gear_ratio * gear_ratio)
            # kp_rotor = 0.0
            # kd_rotor = 0.0
            # rotor_target = 0.0

            cmd = MotorCmd()
            data = MotorData()
            cmd.motorType = self.motor_type
            data.motorType = self.motor_type
            cmd.mode = self._motor_mode
            cmd.id = joint.motor_id
            cmd.kp = kp_rotor
            cmd.kd = kd_rotor
            cmd.q = rotor_target
            cmd.dq = 0.0
            cmd.tau = 0.0
            self.serial.sendRecv(cmd, data)

            self.last_commanded_output_rad[joint.name] = target

            output_pos = (data.q / gear_ratio) * direction - self.zero_offset_rotor_rad[joint.name]
            output_vel = (data.dq / gear_ratio) * direction

            self._validate_reading(joint, output_pos)

            readings[joint.name] = MotorReading(
                joint_name=joint.name,
                output_pos_rad=output_pos,
                output_vel_rad_s=output_vel,
                raw_rotor_pos_rad=data.q,
                torque_est_nm=getattr(data, "tau", 0.0),
                temperature=getattr(data, "temp", None),
                error_flag=getattr(data, "merror", None),
                torque_out_nm=getattr(data, "tau", 0.0) * gear_ratio * direction,
            )
        return readings

    def release_all(self):
        """Sets kp=kd=tau=0 on every motor so they go limp. Always safe to call."""
        for joint in self.joints:
            try:
                cmd = MotorCmd()
                data = MotorData()
                cmd.motorType = self.motor_type
                data.motorType = self.motor_type
                cmd.mode = self._motor_mode
                cmd.id = joint.motor_id
                cmd.kp = 0.0
                cmd.kd = 0.0
                cmd.q = 0.0
                cmd.dq = 0.0
                cmd.tau = 0.0
                self.serial.sendRecv(cmd, data)
            except Exception as e:
                self.logger.error("Failed to release motor %s (id=%d): %s", joint.name, joint.motor_id, e)
        self.logger.info("All motors released (torque off).")


class StepLimitExceeded(SafetyAbort):
    def __init__(self, violations):
        self.violations = violations
        msg = "; ".join(f"{name}: {delta:+.2f} deg" for name, delta in violations)
        super().__init__(f"Commanded step exceeds max_step_deg: {msg}")


class JointLimitExceeded(SafetyAbort):
    def __init__(self, violations):
        self.violations = violations
        parts = []
        for name, deg, lo, hi in violations:
            lo_s = "-inf" if lo is None else f"{lo:.2f}"
            hi_s = "+inf" if hi is None else f"{hi:.2f}"
            parts.append(f"{name}: {deg:+.2f} deg (limits [{lo_s}, {hi_s}])")
        super().__init__(f"Commanded target outside joint limits: {'; '.join(parts)}")


class TiltExceeded(SafetyAbort):
    def __init__(self, tilt_deg: float, limit_deg: float):
        self.tilt_deg = tilt_deg
        super().__init__(f"Body tilt {tilt_deg:.1f} deg exceeds max_tilt_deg {limit_deg:.1f} -- robot is falling")


class MotorErrorDetected(SafetyAbort):
    def __init__(self, joint_name: str, error_flag):
        self.joint_name = joint_name
        self.error_flag = error_flag
        super().__init__(f"Motor error detected on joint '{joint_name}': error_flag={error_flag}")


class MotorOverTemperature(SafetyAbort):
    def __init__(self, joint_name: str, temperature: float, limit: float):
        self.joint_name = joint_name
        self.temperature = temperature
        self.limit = limit
        super().__init__(
            f"Motor over-temperature on joint '{joint_name}': "
            f"{temperature:.1f}C exceeds motor_temp_limit_c={limit:.1f}C"
        )


def check_motor_safety(readings: dict, temp_limit_c: float):
    """Raises MotorErrorDetected or MotorOverTemperature if any reading in
    `readings` (joint_name -> MotorReading) reports a nonzero error flag or
    a temperature above temp_limit_c. Readings with error_flag/temperature
    unsupported by the SDK (None) are skipped for that check."""
    for name, r in readings.items():
        if r.error_flag:
            raise MotorErrorDetected(name, r.error_flag)
        if r.temperature is not None and r.temperature > temp_limit_c:
            raise MotorOverTemperature(name, r.temperature, temp_limit_c)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    logger = logging.getLogger("robot_deploy")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    # Don't propagate to the root logger -- main() also attaches a
    # StreamHandler to this logger below, so propagating on top of that
    # printed every message to the console twice (once via this logger's
    # own handler, once via the root logger's, since messages bubble up by
    # default).
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_dir / f"events_{timestamp}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    csv_path = log_dir / f"control_loop_{timestamp}.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    return logger, csv_writer, csv_file, csv_path


def write_csv_header(csv_writer, policy_joint_order, physical_joint_names, walking: bool = False):
    # NOTE: this must match build_obs()'s actual layout exactly (pos x N,
    # vel x N, 6 IMU terms, then sin(phase)/cos(phase) -- NOT an obs_ref per
    # joint, which build_obs() computes but never appends). A previous
    # version of this header didn't match, which silently shifted every
    # column after it. If you've since added `ref` back into build_obs (the
    # commented-out `obs.extend(ref)` line), update this to match.
    #
    # obs/action columns follow `policy_joint_order` (meta.json's order --
    # what the policy's own vectors are actually indexed by); the
    # target/actual/temp/err columns follow `physical_joint_names`
    # (robot_cfg's order -- purely bookkeeping, doesn't need to match the
    # policy). These two orders are allowed to differ -- see
    # load_and_verify_policy()'s joint_order check and Deployment.build_obs.
    header = ["t_wall", "motion_time"]  # t_wall = measured perf_counter() time since run() started
    for name in policy_joint_order:
        header += [f"obs_pos_{name}"]
    for name in policy_joint_order:
        header += [f"obs_vel_{name}"]
    header += [
        "obs_imu_gravity_x", "obs_imu_gravity_y", "obs_imu_gravity_z",
        "obs_imu_ang_vel_x", "obs_imu_ang_vel_y", "obs_imu_ang_vel_z",
    ]
    header += ["obs_phase_sin", "obs_phase_cos"]
    if walking:
        header += ["obs_command_vx", "obs_command_vy", "obs_command_wz"]
    for name in policy_joint_order:
        header += [f"action_{name}"]
    for name in physical_joint_names:
        header += [f"target_deg_{name}", f"actual_deg_{name}", f"temp_{name}", f"err_{name}"]
    header += ["imu_ms", "policy_ms", "bus_ms"]  # per-step timing breakdown, see analyze_delay.py
    # IMU diagnostic columns, added 2026-09-23 while investigating repeated
    # ImuTelemetryFault hits on the step-in-place policy -- see
    # imu_sensor.py's module docstring (DIAGNOSTIC LOGGING section) for what
    # each of these means and how to read them. Appended at the end so
    # existing column positions/scripts reading this CSV by index are
    # unaffected.
    header += [
        "imu_accel_chip_x", "imu_accel_chip_y", "imu_accel_chip_z",
        "imu_gyro_chip_x", "imu_gyro_chip_y", "imu_gyro_chip_z",
        "imu_accel_norm_mps2", "imu_accel_read_ms", "imu_gyro_read_ms",
        "imu_accel_retries", "imu_gyro_retries",
        "imu_mismatch_deg", "imu_plausible_deg", "imu_consecutive_mismatches",
    ]
    csv_writer.writerow(header)


# ---------------------------------------------------------------------------
# Main control loop
# ---------------------------------------------------------------------------

class Deployment:
    def __init__(
        self,
        robot_cfg: RobotConfig,
        policy,
        logger: logging.Logger,
        csv_writer,
        csv_file,
        policy_joint_order: Optional[list] = None,
        keyframes_path: Optional[Path] = None,
        open_loop_ref: bool = False,
        startup_pose: str = "auto",
        startup_move_duration: float = 2.0,
        action_smoothing: float = 1.0,  # keep in sync with --action-smoothing's default
        max_target_step_deg: Optional[float] = None,
        stop_move_duration: float = 2.0,
        soft_stop_phases: tuple = (0.8, 1.9),
        verbose: bool = False,
        command_meta: Optional[dict] = None,
        gamepad_device: Optional[str] = None,
        reference_library: Optional[Path] = None,
        action_clip: float = 1.0,
    ):
        self.robot_cfg = robot_cfg
        # verbose: print the old per-step CURRENT/TARGETS/IMU/STEP lines.
        # Otherwise one status line per second (see run()). The CSV and the
        # events log are the same either way.
        self.verbose = verbose
        self.stop_move_duration = stop_move_duration
        # motion_time points where a soft stop may begin its ramp to the rest
        # pose. From the feetfix_clamp_276599 hardware logs (2026-10-09):
        # both feet down, body roll at its turning point (roll speed ~0) and
        # every target within ~4-5 deg of default_pos_deg at ~0.8 and ~1.9 s.
        # NOT the reference's own weight-centred points (0 and 1.1 s): the
        # policy already starts the next swing there (right knee target
        # -20 -> +4, left hip roll -12.7 at 1.0-1.08 s), and the first two
        # soft-stop tests ramped from that and fell to the left. Re-check
        # for a new policy (per-phase target distance in the CSV).
        self.soft_stop_phases = tuple(soft_stop_phases)
        self.step_cycle_s = 2.2      # the step-in-place cycle soft_stop_phases are written in
        self.policy = policy
        self.open_loop_ref = open_loop_ref
        self.logger = logger
        self.csv_writer = csv_writer
        self.csv_file = csv_file

        # The order the policy's obs/action vectors are actually indexed by
        # -- from policy.meta.json's joint_order, verified by
        # load_and_verify_policy() to reference the same joints as
        # robot_cfg (as a SET, not by position). build_obs()/run() walk
        # THIS list and look joints up by name, never by position against
        # robot_cfg.joints, so robot_cfg.json's own order (e.g. grouped by
        # leg, for readability/wiring) doesn't need to match it. Falls back
        # to robot_cfg.joint_names for --open-loop-ref, where there's no
        # policy/meta to source an order from and this list is only used
        # for (unused-for-control) obs logging.
        self.policy_joint_order = (
            list(policy_joint_order) if policy_joint_order is not None else robot_cfg.joint_names
        )
        assert set(self.policy_joint_order) == set(robot_cfg.joint_names), (
            "policy_joint_order must reference exactly robot_cfg's joints -- "
            "this should have been caught by load_and_verify_policy()."
        )

        # WALKING (policy meta has a "command" block): the policy also
        # observes the command, motion_time is the 0..1 gait phase advancing
        # by control_dt / period(command), and the command comes from the
        # F710 gamepad (walk_command.py). Soft-stop phases are given in
        # seconds of the 2.2 s step-in-place cycle and converted.
        self.walking = command_meta is not None
        self.cmd_input = None
        if self.walking:
            self.cmd_table = CommandTable(command_meta)
            pad = gp.Gamepad(gamepad_device)
            self.cmd_input = CommandInput(self.cmd_table, pad, robot_cfg.control_dt)
            self.logger.info(
                "WALKING policy: command range vx %+.3f..%+.3f m/s, vy %+.3f..%+.3f m/s, wz %+.2f..%+.2f rad/s "
                "(time scale %.1f); gamepad %s",
                self.cmd_table.lo[0], self.cmd_table.hi[0], self.cmd_table.lo[1], self.cmd_table.hi[1],
                self.cmd_table.lo[2], self.cmd_table.hi[2], self.cmd_table.time_scale,
                pad.path if pad.connected else "NOT FOUND (command stays 0 until it connects)",
            )
        # RESIDUAL-action policies (meta action_mode "residual"): the joint
        # target is the library reference at (command, phase) + action_scale *
        # action, exactly as in QminiLegEnv (cfg.residual_actions).
        self.ref_gait = None
        self.action_clip = float(action_clip)
        if reference_library is not None:
            if not self.walking:
                raise ValueError("a residual-action policy needs the walking command block in its meta")
            self.ref_gait = ReferenceGait(reference_library)
            self.logger.info("RESIDUAL actions: targets = reference gait (%s) + %.2f * action",
                             reference_library, robot_cfg.action_scale)
        write_csv_header(self.csv_writer, self.policy_joint_order, robot_cfg.joint_names, walking=self.walking)

        for joint in robot_cfg.joints:
            if joint.min_deg is None or joint.max_deg is None:
                self.logger.warning(
                    "Joint '%s' has no %s configured in robot_config.json -- "
                    "that side is UNCONSTRAINED and won't trigger a joint-limit "
                    "safety abort. Set min_deg/max_deg once you know this "
                    "joint's safe mechanical range.",
                    joint.name,
                    "min_deg/max_deg" if joint.min_deg is None and joint.max_deg is None
                    else ("min_deg" if joint.min_deg is None else "max_deg"),
                )

        if open_loop_ref:
            self.logger.warning(
                "Running in --open-loop-ref mode: the policy is loaded but NOT "
                "used, joint targets are the raw motion reference. This is for "
                "sim/real matching (tune_pid_isaaclab.py), not normal operation."
            )

        # EMA low-pass on the FINAL decoded target (after default_pose_rad +
        # action_scale * action), applied every step regardless of
        # open_loop_ref (a no-op there at the default). smoothed_t =
        # action_smoothing * target_t + (1 - action_smoothing) * smoothed_{t-1}.
        # 1.0 = off (raw target passed through unchanged).
        #
        # Originally added as a deploy-only diagnostic (isolate whether
        # frame-to-frame jitter, not wiring or a single large target, was
        # tripping a motor fault) with the assumption that if it helped,
        # the real fix belonged in training as an action-rate penalty
        # instead. Tried making it a permanent part of training instead
        # (qmini_leg_env.py's cfg.action_smoothing, same formula/point in
        # the pipeline, hoping a low-pass filter's frequency selectivity
        # could do what a scalar penalty couldn't) -- also failed, same way
        # as the action-rate-penalty attempts: suppressed genuine swing
        # motion without actually stopping the oscillation. See that cfg's
        # comment for the full result and why. Back to deploy-only-
        # diagnostic status, default off. If cfg.action_smoothing is ever
        # turned back on for training, this MUST match it at deploy time --
        # see load_and_verify_policy()'s mismatch check against the
        # policy's metadata sidecar.
        self.action_smoothing = action_smoothing
        self._smoothed_targets: dict = {}

        # Opt-in per-step RATE LIMITER on the final commanded targets
        # (--max-target-step-deg, default off): each joint's target may move
        # at most this many degrees from the previously commanded one. NOT a
        # low-pass filter like action_smoothing (which was tried and
        # reverted because it blanket-suppressed genuine swing motion): it
        # is inactive unless a single step exceeds the limit, so ordinary
        # commands pass through unchanged and only outlier jumps are capped.
        # Added 2026-09-25 for the cycle-1 right_hip_pitch chatter (targets
        # flipping 10-30deg per 20ms step at motion_time~1.15s on hardware
        # while sim's p99 step is ~9deg). Deploy-only, so the policy was not
        # trained against it: when active it turns a max_step_deg SAFETY
        # ABORT into a capped command, so keep it at or below max_step_deg
        # only deliberately and check the clamp log lines afterwards.
        self.max_target_step_deg = max_target_step_deg
        self._prev_commanded_targets: dict = {}
        self.rate_limit_clamp_count = 0
        self.limit_clamp_count = 0  # see RobotConfig.joint_limit_clamp_margin_deg

        # One MotorBus per unique port in robot_config.json -- joints that
        # share a port share a bus, joints with different ports get their
        # own (see module docstring's "MULTIPLE SERIAL BUSSES" section).
        joints_by_port: dict = {}
        for joint in robot_cfg.joints:
            joints_by_port.setdefault(joint.port, []).append(joint)
        self.buses = [MotorBus(port, joints, self.logger) for port, joints in joints_by_port.items()]
        self._joint_bus = {joint.name: bus for bus in self.buses for joint in bus.joints}
        self.logger.info(
            "Initialized %d motor bus(es): %s",
            len(self.buses),
            "; ".join(f"{bus.port} -> {[j.name for j in bus.joints]}" for bus in self.buses),
        )

        # See imu_sensor.py's module docstring -- ITS OWN default AXIS_REMAP
        # is still an unverified placeholder (no robot-config-level
        # confirmation behind it). robot_cfg.imu_axis_remap is a separate
        # value with its own per-config verification status -- see that
        # field's own _imu_comment in the robot_config.json being used.
        # robot_config_qmini_stepinplace.json's remap was verified against
        # real hardware via imu_calibration_check.py on 2026-09-09; other
        # robot_config*.json files may not have been.
        self.imu = imu_sensor.ImuSensor(
            address=robot_cfg.imu_i2c_address,
            axis_remap=robot_cfg.imu_axis_remap or imu_sensor.AXIS_REMAP,
            mount_pitch_deg=robot_cfg.imu_mount_pitch_deg,
            mount_roll_deg=robot_cfg.imu_mount_roll_deg,
        )
        self.logger.info("IMU mount correction: pitch %+.2f deg, roll %+.2f deg",
                         robot_cfg.imu_mount_pitch_deg, robot_cfg.imu_mount_roll_deg)
        if robot_cfg.imu_axis_remap:
            self.logger.info(
                "IMU initialized (axis_remap=%s, from robot_cfg -- verification "
                "status is whatever robot_cfg.json's own _imu_comment says).",
                self.imu.axis_remap,
            )
        else:
            self.logger.info(
                "IMU initialized (axis_remap=%s, imu_sensor.py's own default) "
                "-- UNVERIFIED, see imu_sensor.py and run imu_calibration_check.py "
                "if you haven't already.",
                self.imu.axis_remap,
            )

        # Walking bundles take phase and reference from the gait library; the
        # keyframe clip is only needed for step-in-place / open-loop runs.
        if keyframes_path is None and self.walking and not open_loop_ref:
            self.motion = None
            self.logger.info("Walking bundle: no keyframe clip (phase and reference from the gait library).")
        elif keyframes_path is None:
            raise ValueError(
                "keyframes_path is required -- pass --keyframes pointing at "
                "the clip this robot_config.json's joints were tuned "
                "against (e.g. keyframes_forward_slow_all_joints_4x.json). "
                "There is no built-in default clip: a stale/wrong joint "
                "count here would silently drift from what training used."
            )
        else:
            self.motion = MotionReference.from_json(keyframes_path, n_joints=len(robot_cfg.joints))
            self.logger.info("Loaded keyframes from %s", keyframes_path)
        self.motion_time = 0.0

        # Fixed anchor pose each joint's action is decoded relative to --
        # target = default_pose_rad + action_scale * action. Deliberately
        # NOT derived from self.motion (the keyframes/MotionReference
        # above): that's the reference *animation*, this is the single
        # fixed calibration pose from robot_config.json, matching
        # training's default_joint_pos. See run() and JointConfig.
        self.default_pose_rad = {
            j.name: math.radians(j.default_pos_deg) for j in robot_cfg.joints
        }
        # Where the robot stands while the policy is NOT running (startup
        # move, soft stop): default_pos_deg + startup_offset_deg, or for a
        # residual walking bundle the reference stance the policy starts on
        # (zero command, phase 0) + startup_offset_deg.
        if self.ref_gait is not None:
            stance = self.ref_gait.joint_ref([0.0, 0.0, 0.0], 0.0)
            self.rest_pose_rad = {
                j.name: stance[j.name] + math.radians(j.startup_offset_deg) for j in robot_cfg.joints
            }
            self.logger.info("Rest pose = reference stance + startup_offset_deg: %s", "  ".join(
                f"{j.name}={math.degrees(self.rest_pose_rad[j.name]):+.1f}" for j in robot_cfg.joints))
        else:
            self.rest_pose_rad = {
                j.name: math.radians(j.default_pos_deg + j.startup_offset_deg) for j in robot_cfg.joints
            }

        # "auto" resolves to "keyframe" only for --open-loop-ref (which
        # needs to start on the reference trajectory it's about to command
        # directly), else "default" -- matching how QminiLegEnv now resets
        # each episode to default_joint_pos (see qmini.py's
        # ArticulationCfg.InitialStateCfg and _apply_action's anchor pose)
        # before the policy starts acting on it.
        if startup_pose == "auto":
            startup_pose = "keyframe" if open_loop_ref else "default"
        if startup_pose not in ("zero", "default", "keyframe", "none"):
            raise ValueError(f"Unknown --startup-pose '{startup_pose}', expected zero|default|keyframe|none|auto")
        self.startup_pose_mode = startup_pose
        self.startup_move_duration = startup_move_duration

        self._stop = False
        signal.signal(signal.SIGINT, self._handle_stop_signal)
        signal.signal(signal.SIGTERM, self._handle_stop_signal)

    def _handle_stop_signal(self, signum, frame):
        self.logger.warning("Received signal %s -- stopping and releasing motors.", signum)
        self._stop = True

    # -- multi-bus helpers: dispatch each joint to its owning MotorBus and
    # merge results, so callers can work in terms of "all robot joints"
    # without caring how they're split across serial buses. --

    def _read_all_motors(self) -> dict:
        return {j.name: self._joint_bus[j.name].read_motor(j) for j in self.robot_cfg.joints}

    def _validate_targets_all(self, targets: dict, max_step_deg: float):
        """Checks joint limits AND step limits on every bus before anything
        is sent, so a violation on one bus can never be discovered after
        another bus has already been commanded."""
        for bus in self.buses:
            bus.check_joint_limits(targets)
            bus.check_step_limits(targets, max_step_deg)

    def _send_targets_all(self, targets: dict) -> dict:
        readings = {}
        for bus in self.buses:
            readings.update(bus.send_targets(targets))
        return readings

    def _release_all(self):
        for bus in self.buses:
            bus.release_all()

    def _startup_pose_targets(self) -> dict:
        if self.startup_pose_mode == "zero":
            return {j.name: 0.0 for j in self.robot_cfg.joints}
        elif self.startup_pose_mode == "default":
            return dict(self.rest_pose_rad)
        elif self.startup_pose_mode == "keyframe":
            # Zipped positionally against robot_cfg.joints (NOT
            # policy_joint_order) -- this is a property of the shared
            # keyframes clip, which is authored in the same order
            # robot_cfg.json lists its joints in (grouped by leg), not the
            # policy's training order. Unlike build_obs/run() above, there
            # is no meta.json here to source a name-verified order from.
            if self.motion is None:
                raise ValueError("--startup-pose keyframe needs --keyframes")
            ref = self.motion.sample(0.0)
            return {joint.name: ref[i] for i, joint in enumerate(self.robot_cfg.joints)}
        else:
            raise ValueError(f"_startup_pose_targets() called with mode='none'")

    def move_to_pose(self, target_output_rad: dict, duration: float, start: Optional[dict] = None,
                     label: Optional[str] = None, tilt_guard: bool = False) -> dict:
        """
        Smoothly ramps every joint from its CURRENT position (freshly read,
        not assumed) to target_output_rad over `duration` seconds, at
        robot_cfg.control_dt and each joint's normal kp/kd. Splits the move
        into enough steps that no single step should exceed half of
        robot_cfg.max_step_deg, extending the move beyond `duration` if the
        requested duration would require bigger steps than that -- slower
        and safe beats fast and tripping the StepLimitExceeded abort
        partway through a startup move.

        `start` (the soft stop): ramp from these targets (the last commanded
        ones) instead of a fresh read -- read_motor() is a kp=kd=0 command,
        i.e. it would drop the standing robot for a moment. `tilt_guard`
        reads the IMU every step and aborts past robot_cfg.max_tilt_deg.
        Returns the last step's readings.
        """
        dt = self.robot_cfg.control_dt
        if start is None:
            readings = self._read_all_motors()
            check_motor_safety(readings, self.robot_cfg.motor_temp_limit_c)
            current = {name: r.output_pos_rad for name, r in readings.items()}
        else:
            readings = {}
            current = dict(start)

        max_step_rad = math.radians(self.robot_cfg.max_step_deg)
        max_delta = max(abs(target_output_rad[name] - current[name]) for name in current)
        min_steps_for_safety = max(1, math.ceil(max_delta / (max_step_rad * 0.5)))
        n_steps = max(min_steps_for_safety, max(1, int(round(duration / dt))))
        actual_duration = n_steps * dt

        label = label or f"'{self.startup_pose_mode}' startup"
        self.logger.info(
            "Moving to %s pose over %.2fs (%d steps @ %.0fms, largest joint delta %.1f deg)...",
            label, actual_duration, n_steps, dt * 1000, math.degrees(max_delta),
        )

        try:
            for step in range(1, n_steps + 1):
                step_start = time.perf_counter()
                alpha = step / n_steps
                targets = {
                    name: current[name] + alpha * (target_output_rad[name] - current[name])
                    for name in current
                }
                if tilt_guard:
                    gravity_dir, _ = self.imu.read_robot_frame()
                    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -gravity_dir[2]))))
                    if step == 1 or step % 10 == 0:
                        self.logger.info(
                            "  %s ramp %3.0f%%: body roll %+5.1f pitch %+5.1f deg (IMU)", label, 100.0 * alpha,
                            math.degrees(math.asin(max(-1.0, min(1.0, gravity_dir[0])))),
                            math.degrees(math.asin(max(-1.0, min(1.0, gravity_dir[1])))),
                        )
                    if tilt_deg > self.robot_cfg.max_tilt_deg:
                        raise TiltExceeded(tilt_deg, self.robot_cfg.max_tilt_deg)
                self._validate_targets_all(targets, self.robot_cfg.max_step_deg)
                readings = self._send_targets_all(targets)
                check_motor_safety(readings, self.robot_cfg.motor_temp_limit_c)
                elapsed = time.perf_counter() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
        except SafetyAbort as e:
            self.logger.error("SAFETY ABORT during the move to the %s pose: %s", label, e)
            self._release_all()
            raise

        self.logger.info("%s pose reached.", label[0].upper() + label[1:])
        return readings

    def _last_commanded_targets(self) -> dict:
        """What every motor was last told to hold (MotorBus.send_targets keeps it)."""
        targets = {}
        for bus in self.buses:
            targets.update(bus.last_commanded_output_rad)
        return targets

    def _enter_pressed(self) -> bool:
        """Non-blocking check for a line typed on the terminal (Enter = soft stop)."""
        if not sys.stdin.isatty():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return False
        sys.stdin.readline()
        return True

    def _hold_and_ask(self, targets: dict, question: str, pad_answer: Optional[str] = None):
        """Keeps commanding `targets` every control step (with the usual limit
        and motor checks) while waiting for an answer on the terminal, instead
        of a blocking input(): Ctrl+C still works here (the SIGINT handler only
        sets self._stop, which a blocking input() would never look at).
        pad_answer: if set (walking), a gamepad B or A press answers with it.
        Returns (answer or None on Ctrl+C/SIGTERM, last readings)."""
        dt = self.robot_cfg.control_dt
        print(question, end="", flush=True)
        pad = self.cmd_input.pad if (pad_answer is not None and self.walking) else None
        if pad is not None:
            # drop presses from before the hold (the B that started the soft stop)
            pad.poll(); pad.pressed(gp.BTN_B); pad.pressed(gp.BTN_A)
        readings = {}
        while not self._stop:
            step_start = time.perf_counter()
            self._validate_targets_all(targets, self.robot_cfg.max_step_deg)
            readings = self._send_targets_all(targets)
            check_motor_safety(readings, self.robot_cfg.motor_temp_limit_c)
            if pad is not None and pad.poll():
                b, a = pad.pressed(gp.BTN_B), pad.pressed(gp.BTN_A)
                if b or a:
                    print(f"[pad {'B' if b else 'A'}]", flush=True)
                    return pad_answer, readings
            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if ready:
                return sys.stdin.readline().strip().lower(), readings
            elapsed = time.perf_counter() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
        print()
        return None, readings

    def _soft_stop(self, last_targets: dict):
        """Ramps from the last commanded targets to the rest pose (tilt-guarded),
        then holds it and asks whether to release the motors. Returns
        (release, readings)."""
        self.move_to_pose(self.rest_pose_rad, self.stop_move_duration, start=last_targets,
                          label="rest", tilt_guard=True)
        answer, readings = self._hold_and_ask(
            self.rest_pose_rad,
            "Soft stop: holding the rest pose. Release motors? [Y/n] (n or gamepad B/A = start the policy again) ",
            pad_answer="n",
        )
        if answer is None or answer in ("", "y", "yes"):
            self.logger.info("Soft stop finished, releasing motors.")
            return True, readings
        self.logger.info("Restarting the policy from the rest pose (motion_time 0).")
        return False, readings

    def print_startup_table(self):
        """One table for all buses. Absolute calibration: how far each joint is
        from the reference stand pose ('!' past stand_pose_warn_deg) -- the
        number to check before enabling. Relative calibration (no reference
        file): the old raw/calibrated readings."""
        rows = [row for bus in self.buses for row in bus.startup_rows()]
        absolute = any(dev is not None for _, _, dev, _, _ in rows)
        warn = self.robot_cfg.stand_pose_warn_deg
        print()
        if absolute:
            print(f"=== Startup pose vs reference stand pose (absolute calibration, warn > {warn:.1f} deg) ===")
            print(f"{'joint':<16} {'vs ref':>8}  {'angle':>8}")
            for name, meas, dev, _raw, _inv in rows:
                flag = "  <-- re-seat?" if dev is not None and abs(dev) > warn else ""
                dev_s = "relative" if dev is None else f"{dev:+.2f}"
                print(f"{name:<16} {dev_s:>8}  {meas:>+8.2f}{flag}")
        else:
            print("=== Startup motor check (relative calibration: this pose IS the zero pose) ===")
            print(f"{'joint':<16} {'raw_deg':>9} {'calib_deg':>10} {'invert':>7}")
            for name, meas, _dev, raw, inv in rows:
                print(f"{name:<16} {raw:>9.2f} {meas:>10.2f} {str(inv):>7}")
        print()

    def startup_sequence(self):
        self.logger.info("Calibrating from current motor positions...")
        reference = self.robot_cfg.stand_pose_reference_data
        if self.robot_cfg.stand_pose_reference and reference is None:
            raise SystemExit(
                f"stand_pose_reference {self.robot_cfg.stand_pose_reference} does not exist -- "
                f"record it first with --record-stand-pose (robot carefully placed on its stand)."
            )
        for bus in self.buses:
            bus.calibrate_from_startup_position(reference.get("raw_deg") if reference else None)
        self.print_startup_table()
        if reference:
            devs = {n: d for bus in self.buses for n, d in bus.stand_deviation_deg.items() if d is not None}
            missing = [j.name for j in self.robot_cfg.joints if j.name not in devs]
            self.logger.info(
                "Absolute calibration from %s (recorded %s). Startup pose vs reference stand pose: %s",
                self.robot_cfg.stand_pose_reference, reference.get("recorded", "?"),
                ", ".join(f"{n} {d:+.2f}" for n, d in devs.items()),
            )
            if missing:
                self.logger.warning("No reference for %s -- those joints use the old relative calibration.", missing)
            off = {n: d for n, d in devs.items() if abs(d) > self.robot_cfg.stand_pose_warn_deg}
            if off:
                self.logger.warning(
                    "Startup pose differs from the reference stand pose by more than %.1f deg: %s. "
                    "The joint angles are still measured correctly (absolute calibration); this is only a "
                    "problem if the stand placement itself is off -- or a motor was reassembled since the "
                    "reference was recorded (then re-record with --record-stand-pose).",
                    self.robot_cfg.stand_pose_warn_deg, ", ".join(f"{n} {d:+.2f}" for n, d in off.items()),
                )

        if self.robot_cfg.imu_gyro_bias_calibration and getattr(self, "imu", None) is not None:
            # the robot is still on its stand with the motors limp right now
            self.imu.calibrate_gyro_bias(self.logger, max_std_dps=self.robot_cfg.imu_gyro_bias_max_std_dps,
                                         fallback_dps=self.robot_cfg.imu_gyro_bias_fallback_dps)

        answer = input(
            "Check the table above. Enable motors and start policy? [y/N] "
        )
        if answer.strip().lower() != "y":
            self.logger.info("User declined startup confirmation. Exiting without enabling motors.")
            sys.exit(0)

        if self.startup_pose_mode != "none":
            pose = self._startup_pose_targets()
            self.move_to_pose(pose, self.startup_move_duration)
            # held (re-commanded every step) while waiting, so Ctrl+C works
            answer, _ = self._hold_and_ask(pose, "Start pose reached: Continue and start policy? [y/N] ")
        else:
            answer = input("Continue and start policy? [y/N] ")
        if answer is None or answer.strip().lower() != "y":
            self.logger.info("User declined startup confirmation. Releasing motors and exiting.")
            self._release_all()
            sys.exit(0)

    @property
    def cycle_length(self) -> float:
        """motion_time wraps at this: the keyframe clip length, or 1.0 (phase) when walking."""
        return 1.0 if self.walking else self.motion.length

    def phase_step(self, dt: float) -> float:
        return dt / self.cmd_table.period_s(self.cmd_input.cmd) if self.walking else dt

    def build_obs(self, readings: dict) -> torch.Tensor:
        obs = []
        # Walk policy_joint_order (NOT robot_cfg.joints) so the obs vector
        # is indexed exactly the way the policy was trained, regardless of
        # what order robot_cfg.json happens to list joints in.
        for name in self.policy_joint_order:
            obs.append(readings[name].output_pos_rad)
        for name in self.policy_joint_order:
            obs.append(readings[name].output_vel_rad_s)

        # Must exactly match QminiLegEnv._get_observations' (projected_gravity_b,
        # root_ang_vel_b) -- gravity_dir here is already sign-flipped to a
        # gravity-DIRECTION unit vector (down when level), not the raw
        # accelerometer reading. See imu_sensor.py.
        imu_start = time.perf_counter()
        gravity_dir, ang_vel_rad_s = self.imu.read_robot_frame()
        self._last_imu_ms = (time.perf_counter() - imu_start) * 1000.0
        self._last_imu_reading = (gravity_dir, ang_vel_rad_s)  # for run()'s console print
        obs.extend(gravity_dir)
        obs.extend(ang_vel_rad_s)

        # RE-ADOPTED 2026-09-08, back to sin(phase)/cos(phase) -- must match
        # QminiLegEnv._get_observations exactly. See observation_space's
        # comment there for the full story.
        phase = 2.0 * math.pi * self.motion_time / self.cycle_length
        obs.append(math.sin(phase))
        obs.append(math.cos(phase))
        if self.walking:
            obs.extend(self.cmd_input.cmd)       # (vx forward, vy left, wz CCW), as in QminiLegEnv
        # obs.extend(ref)
        return torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

    def run(self):
        dt = self.robot_cfg.control_dt
        step = 0
        run_start = time.perf_counter()
        try:
            # Re-command what the motors were last told rather than
            # _read_all_motors(): a read is a kp=kd=0 command, which dropped
            # the robot for a moment right before the first policy step.
            hold = self._last_commanded_targets()
            self._validate_targets_all(hold, self.robot_cfg.max_step_deg)
            new_readings = self._send_targets_all(hold)
            check_motor_safety(new_readings, self.robot_cfg.motor_temp_limit_c)

            # Re-warm the policy right before the timed loop starts, not
            # just once at load time. load_and_verify_policy() already
            # does a dummy forward pass, but that happens BEFORE the
            # "Enable motors and start policy?" / "Continue and start
            # policy?" prompts and the 2s move-to-pose sequence -- an
            # operator-paced gap that can easily be tens of seconds. A
            # compiled TorchScript graph staying idle that long can still
            # see a slow first real call afterward (CPU frequency scaling
            # down, cache eviction) even though the graph itself never
            # got un-warmed. Added after a real deploy attempt showed
            # policy_ms=22.4ms on the very first control step (vs. the
            # usual ~1-2ms), overrunning the 20ms loop budget (42.4ms
            # total) and immediately preceding a multi-motor communication
            # timeout and SAFETY ABORT -- the slow step is the likely
            # trigger, not a coincidence. Uses a real obs (from the
            # reading just taken above), not zeros, so it exercises the
            # same shapes/dtypes the real loop will use.
            if not self.open_loop_ref:
                warm_obs = self.build_obs(new_readings)
                with torch.no_grad():
                    for _ in range(5):
                        self.policy(warm_obs)

            # Soft stop (Enter): keep running the policy until motion_time
            # reaches the next of self.soft_stop_phases, then ramp to the rest
            # pose and ask whether to release. Ctrl+C stays the immediate stop.
            soft_stop_requested = False
            # A full (generation-2) garbage collection walks every tracked
            # object -- torch, the logging machinery -- and stalled the loop
            # ~95 ms (5 control steps) once per run on the Pi, at the same CSV
            # row (4429, t 88.9 s) in all three 2026-10-16 walking runs. Collect
            # now and move the survivors to the permanent generation so later
            # collections only see objects created during the run.
            gc.collect()
            gc.freeze()
            print("Policy running.  Enter = soft stop (finish the step, back to the rest pose)   "
                  "Ctrl+C = immediate stop (motors off)", flush=True)
            if self.walking:
                print("Gamepad: left stick = forward/back + turn, right stick = strafe, B = soft stop "
                      "(the command ramps to zero first), B or A while holding the rest pose = start again",
                      flush=True)
                self.cmd_input.pad.poll()
                self.cmd_input.pad.pressed(gp.BTN_B)      # drop a B press from before the start
            status_due = run_start + 1.0
            max_tilt_win = 0.0
            max_loop_ms_win = 0.0

            while not self._stop:
                loop_start = time.perf_counter()

                readings = new_readings

                if self.walking:
                    self.cmd_input.update()
                    pad = self.cmd_input.pad
                    if pad.connected != getattr(self, "_pad_was_connected", pad.connected):
                        self.logger.warning("Gamepad %s -- command %s.", "connected" if pad.connected else "DISCONNECTED",
                                            "follows the sticks" if pad.connected else "ramps to zero")
                    self._pad_was_connected = pad.connected
                    if pad.connected and pad.pressed(gp.BTN_B) and not soft_stop_requested:
                        soft_stop_from_pad = True
                    else:
                        soft_stop_from_pad = False
                else:
                    soft_stop_from_pad = False

                if self.verbose:
                    self._print_joint_row("CURRENT", {n: r.output_pos_rad for n, r in readings.items()})
                try:
                    obs = self.build_obs(readings)
                except imu_sensor.ImuTelemetryFault:
                    # Write the best-effort diagnostic row HERE, before
                    # re-raising -- run()'s own `finally:` below closes
                    # self.csv_file unconditionally as this exception
                    # propagates out, so writing it any later (e.g. in
                    # main()'s except clause, as an earlier version of this
                    # fix tried) hits a closed file every time. See
                    # blank_row_for_fault's docstring / imu_sensor.py's
                    # DIAGNOSTIC LOGGING section.
                    t_wall = loop_start - run_start
                    self.blank_row_for_fault(t_wall)
                    raise
                imu_ms = self._last_imu_ms
                gravity_dir, ang_vel_rad_s = self._last_imu_reading
                if self.verbose:
                    print(
                        f"IMU  gravity(x,y,z)=({gravity_dir[0]:+.3f}, {gravity_dir[1]:+.3f}, {gravity_dir[2]:+.3f})"
                        f"  [expect ~(0,0,-1) when level]"
                        f"  ang_vel_deg_s=({math.degrees(ang_vel_rad_s[0]):+7.2f}, "
                        f"{math.degrees(ang_vel_rad_s[1]):+7.2f}, {math.degrees(ang_vel_rad_s[2]):+7.2f})"
                        f"  imu_ms={imu_ms:.1f}"
                    )

                ref = self.motion.sample(self.motion_time) if self.motion is not None else None

                policy_start = time.perf_counter()
                if self.open_loop_ref:
                    # Bypass the policy entirely -- targets are the raw
                    # reference trajectory. Used to capture a real-robot
                    # trace to compare against tune_pid_isaaclab.py. Zipped
                    # against robot_cfg.joints, same as _startup_pose_targets'
                    # "keyframe" branch -- see the comment there.
                    action = [0.0] * len(self.robot_cfg.joints)
                    targets = {joint.name: ref[i] for i, joint in enumerate(self.robot_cfg.joints)}
                else:
                    with torch.no_grad():
                        action = self.policy(obs).squeeze(0).numpy()
                    # = the training clip: QminiLegEnvCfg.residual_action_clip for
                    # residual policies (policy meta action_clip); +-1 for the
                    # absolute step-in-place policies as before
                    action = action.clip(-self.action_clip, self.action_clip)
                    # Must mirror QminiLegEnv._apply_action exactly: action
                    # is a small offset from the fixed default_pose_rad
                    # anchor, scaled by action_scale -- NOT an absolute
                    # target. See JointConfig.default_pos_deg. Indexed by
                    # policy_joint_order (matching build_obs above), NOT
                    # robot_cfg.joints -- action[i] means whatever joint
                    # policy_joint_order[i] names, which may not be
                    # robot_cfg.joints[i].
                    if self.ref_gait is not None:
                        # the target the sim applies after this step's phase
                        # advance: reference at the NEXT phase (see
                        # QminiLegEnv._pre_physics_step, residual branch)
                        ref = self.ref_gait.joint_ref(self.cmd_input.cmd,
                                                      (self.motion_time + self.phase_step(dt)) % 1.0)
                        targets = {
                            name: ref[name] + self.robot_cfg.action_scale * float(action[i])
                            for i, name in enumerate(self.policy_joint_order)
                        }
                    else:
                        targets = {
                            name: self.default_pose_rad[name]
                            + self.robot_cfg.action_scale * float(action[i])
                            for i, name in enumerate(self.policy_joint_order)
                        }
                policy_ms = (time.perf_counter() - policy_start) * 1000.0

                # See FROZEN_JOINTS' module-level comment -- temporary,
                # remove once a retrained policy is deployed.
                for name in FROZEN_JOINTS:
                    if name in targets:
                        targets[name] = self.default_pose_rad[name]

                if self.action_smoothing < 1.0:
                    for name, t in targets.items():
                        prev = self._smoothed_targets.get(name)
                        smoothed = t if prev is None else (
                            self.action_smoothing * t + (1.0 - self.action_smoothing) * prev
                        )
                        self._smoothed_targets[name] = smoothed
                        targets[name] = smoothed

                if self.max_target_step_deg is not None:
                    limit_rad = math.radians(self.max_target_step_deg)
                    for name, t in list(targets.items()):
                        prev = self._prev_commanded_targets.get(name)
                        if prev is not None and abs(t - prev) > limit_rad:
                            clamped = prev + math.copysign(limit_rad, t - prev)
                            self.rate_limit_clamp_count += 1
                            self.logger.warning(
                                "RATE LIMIT: %s target step %+.2f deg capped to %+.2f deg (clamp #%d)",
                                name, math.degrees(t - prev), math.degrees(clamped - prev),
                                self.rate_limit_clamp_count,
                            )
                            t = clamped
                            targets[name] = t
                        self._prev_commanded_targets[name] = t

                # Joint-limit clamp, see RobotConfig.joint_limit_clamp_margin_deg.
                margin = self.robot_cfg.joint_limit_clamp_margin_deg
                if margin is not None:
                    excess_ok = self.robot_cfg.joint_limit_abort_excess_deg
                    for joint in self.robot_cfg.joints:
                        t_deg = math.degrees(targets[joint.name])
                        lo, hi = joint.min_deg, joint.max_deg
                        if (hi is not None and t_deg > hi + excess_ok) or (lo is not None and t_deg < lo - excess_ok):
                            continue  # far out of range: leave it, check_joint_limits aborts
                        clamped_deg = t_deg
                        if hi is not None and t_deg > hi - margin:
                            clamped_deg = hi - margin
                        elif lo is not None and t_deg < lo + margin:
                            clamped_deg = lo + margin
                        if clamped_deg != t_deg:
                            self.limit_clamp_count += 1
                            self.logger.warning(
                                "LIMIT CLAMP: %s target %+.2f deg clamped to %+.2f deg (limits [%s, %s], clamp #%d)",
                                joint.name, t_deg, clamped_deg, lo, hi, self.limit_clamp_count,
                            )
                            targets[joint.name] = math.radians(clamped_deg)
                            if self.max_target_step_deg is not None:
                                self._prev_commanded_targets[joint.name] = targets[joint.name]

                if self.verbose:
                    self._print_joint_row("TARGETS", targets)

                bus_start = time.perf_counter()
                try:
                    # Fall guard on the gyro-filtered gravity estimate (the one
                    # the policy sees), added 2026-10-05 when imu_sensor's
                    # accel/gyro consistency check was loosened -- that check
                    # had been the only thing stopping a fall. Real runs peak
                    # at ~29 deg (hanging back in the rope).
                    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -gravity_dir[2]))))
                    if tilt_deg > self.robot_cfg.max_tilt_deg:
                        raise TiltExceeded(tilt_deg, self.robot_cfg.max_tilt_deg)
                    self._validate_targets_all(targets, self.robot_cfg.max_step_deg)
                    new_readings = self._send_targets_all(targets)
                    check_motor_safety(new_readings, self.robot_cfg.motor_temp_limit_c)
                except SafetyAbort as e:
                    self.logger.error("SAFETY ABORT: %s", e)
                    # Log the ATTEMPTED step before releasing/re-raising --
                    # otherwise a SafetyAbort on literally the first step
                    # (as happened when a policy commanded a target outside
                    # joint limits right out of the startup pose) leaves
                    # the CSV completely empty, with no record of the
                    # obs/action/targets that caused it -- exactly the
                    # moment that trail matters most. `readings` stands in
                    # for new_readings (validation failed before anything
                    # was actually sent, so there's no post-send reading);
                    # this row's actual_deg columns reflect state BEFORE
                    # the rejected command, not after.
                    bus_ms = (time.perf_counter() - bus_start) * 1000.0
                    t_wall = loop_start - run_start
                    self._log_step(step, t_wall, readings, obs, action, targets, readings, imu_ms, policy_ms, bus_ms)
                    self._release_all()
                    raise
                bus_ms = (time.perf_counter() - bus_start) * 1000.0

                t_wall = loop_start - run_start
                self._log_step(step, t_wall, readings, obs, action, targets, new_readings, imu_ms, policy_ms, bus_ms)

                prev_motion_time = self.motion_time
                self.motion_time = (self.motion_time + self.phase_step(dt)) % self.cycle_length
                step += 1
                if self.verbose:
                    print(f"STEP: {step}  MOTION_TIME: {self.motion_time}")

                if not soft_stop_requested and (self._enter_pressed() or soft_stop_from_pad):
                    soft_stop_requested = True
                    if self.walking:
                        # stop walking first: the command ramps to zero, the
                        # stop phase is chosen once it is zero
                        self.cmd_input.hold_zero = True
                        stop_at = None
                        self.logger.info("Soft stop requested (command %s) -- ramping the command to zero first.",
                                         [round(v, 3) for v in self.cmd_input.cmd])
                    else:
                        stop_at = min(self.soft_stop_phases,
                                      key=lambda p: (p - self.motion_time) % self.cycle_length)
                        self.logger.info("Soft stop requested at motion_time %.2f s -- finishing the step, "
                                         "stopping at motion_time %.2f s.", self.motion_time, stop_at)
                if soft_stop_requested and self.walking and stop_at is None and self.cmd_input.is_zero():
                    phases = [p / self.step_cycle_s for p in self.soft_stop_phases]
                    stop_at = min(phases, key=lambda p: (p - self.motion_time) % 1.0)
                    self.logger.info("Command is zero -- stopping at phase %.2f (now %.2f).", stop_at, self.motion_time)
                wrapped = self.motion_time < prev_motion_time
                if soft_stop_requested and stop_at is not None and (
                    (prev_motion_time < stop_at <= self.motion_time)
                    or (wrapped and (stop_at > prev_motion_time or stop_at <= self.motion_time))
                ):
                    self.csv_file.flush()
                    release, new_readings = self._soft_stop(targets)
                    if release:
                        break
                    # start again, as after startup: from motion_time 0
                    soft_stop_requested = False
                    self.motion_time = 0.0
                    if self.walking:
                        self.cmd_input.hold_zero = False
                    self._smoothed_targets.clear()
                    self._prev_commanded_targets = dict(self.rest_pose_rad)
                    # the IMU was not read during the hold: start its filter
                    # fresh (see imu_sensor.MAX_PROPAGATION_DT_S)
                    self.imu.reset_filter()
                    status_due = time.perf_counter() + 1.0
                    print("Policy running.  Enter = soft stop   Ctrl+C = immediate stop", flush=True)
                    continue

                elapsed = time.perf_counter() - loop_start
                max_tilt_win = max(max_tilt_win, tilt_deg)
                max_loop_ms_win = max(max_loop_ms_win, elapsed * 1000.0)
                if not self.verbose and loop_start >= status_due:
                    temps = [r.temperature for r in new_readings.values() if r.temperature is not None]
                    print(
                        f"t {loop_start - run_start:6.1f}s  step {step:6d}  motion_time {self.motion_time:4.2f}"
                        f"  |  tilt {tilt_deg:4.1f} (max {max_tilt_win:4.1f}) deg"
                        f"  |  motor temp max {max(temps) if temps else float('nan'):.0f} C"
                        f"  |  loop max {max_loop_ms_win:4.1f} ms"
                        f"  |  clamps: limit {self.limit_clamp_count}, rate {self.rate_limit_clamp_count}"
                        + (f"  |  cmd vx {self.cmd_input.cmd[0]:+.3f} vy {self.cmd_input.cmd[1]:+.3f} wz {self.cmd_input.cmd[2]:+.2f}"
                           f"{'' if self.cmd_input.pad.connected else ' (NO PAD)'}" if self.walking else ""),
                        flush=True,
                    )
                    status_due = loop_start + 1.0
                    max_tilt_win = 0.0
                    max_loop_ms_win = 0.0
                sleep_time = dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                elif elapsed > dt * 1.5:
                    self.logger.warning(
                        "Control loop overrun: %.1f ms (target %.1f ms) -- imu %.1f ms, policy %.1f ms, bus %.1f ms",
                        elapsed * 1000, dt * 1000, imu_ms, policy_ms, bus_ms,
                    )
        finally:
            self._release_all()
            self.csv_file.close()
            self.logger.info("Deployment stopped, motors released, log file closed. "
                             "Joint-limit clamps: %d, rate-limit clamps: %d.",
                             self.limit_clamp_count, self.rate_limit_clamp_count)

    @staticmethod
    def _print_joint_row(tag: str, values_rad: dict):
        for side in ("left", "right"):
            print(f"{tag} {side.upper():>5} " + "  ".join(
                f"{j.upper().replace('_', ' ')}: {math.degrees(values_rad[f'{side}_{j}']):10.5f}"
                for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
            ))

    def _imu_diagnostic_row(self):
        """Row tail matching write_csv_header's IMU diagnostic columns --
        see imu_sensor.py's last_diagnostics / DIAGNOSTIC LOGGING section.
        Shared by _log_step (normal rows) and the fault handler in main()
        (the one read that never reaches _log_step normally, see there)."""
        d = self.imu.last_diagnostics
        if d is None:
            return [""] * 14
        return [
            d.accel_chip_mps2[0], d.accel_chip_mps2[1], d.accel_chip_mps2[2],
            d.gyro_chip_rads[0], d.gyro_chip_rads[1], d.gyro_chip_rads[2],
            d.accel_norm_mps2, d.accel_read_ms, d.gyro_read_ms,
            d.accel_read_retries, d.gyro_read_retries,
            d.mismatch_deg, d.plausible_deg, d.consecutive_mismatches,
        ]

    def blank_row_for_fault(self, t_wall):
        """Writes a best-effort CSV row for a read that raised before a
        normal _log_step call could happen (e.g. ImuTelemetryFault fires
        inside build_obs(), before obs/action/targets exist for that step)
        -- otherwise the single most diagnostically important read of the
        whole run silently never appears in the CSV. Every column this
        step doesn't have a value for is left blank; t_wall, motion_time,
        and the IMU diagnostic tail (self.imu.last_diagnostics, populated
        even on the read that triggered the fault -- see
        read_robot_frame()) are filled in."""
        n_joints = len(self.policy_joint_order)
        n_phys = len(self.robot_cfg.joints)
        normal_len = 2 + n_joints * 2 + 6 + 2 + n_joints + n_phys * 4 + 3
        row = [""] * normal_len
        row[0] = t_wall
        row[1] = self.motion_time
        row += self._imu_diagnostic_row()
        self.csv_writer.writerow(row)
        self.csv_file.flush()

    def _log_step(self, step, t_wall, readings, obs, action, targets, new_readings, imu_ms, policy_ms, bus_ms):
        # NOTE: 't' is now the measured wall-clock time since run() started,
        # NOT step * control_dt. If your loop is overrunning control_dt
        # (watch the "Control loop overrun" warnings), those two diverge --
        # use this column, not the step index, when aligning against sim
        # traces or computing achieved control rate.
        row = [t_wall, self.motion_time]
        obs_list = obs.squeeze(0).tolist()
        row += obs_list
        row += list(action)
        for joint in self.robot_cfg.joints:
            r = new_readings[joint.name]
            row += [
                math.degrees(targets[joint.name]),
                math.degrees(r.output_pos_rad),
                r.temperature if r.temperature is not None else "",
                r.error_flag if r.error_flag is not None else "",
            ]
        row += [imu_ms, policy_ms, bus_ms]
        row += self._imu_diagnostic_row()
        self.csv_writer.writerow(row)
        if step % 50 == 0:
            self.csv_file.flush()


def record_stand_pose(robot_cfg: RobotConfig, logger: logging.Logger, samples: int = 20):
    """Writes robot_cfg.stand_pose_reference: every joint's raw (uncalibrated,
    output-side) reading, averaged over `samples` pure reads. Motors stay limp.
    Place the robot on its stand in the exact reference pose first -- this
    pose becomes the zero of every later power-on (see RobotConfig)."""
    if not robot_cfg.stand_pose_reference:
        raise SystemExit("Set \"stand_pose_reference\" (a file name) in the robot config first.")
    joints_by_port: dict = {}
    for joint in robot_cfg.joints:
        joints_by_port.setdefault(joint.port, []).append(joint)
    buses = [MotorBus(port, joints, logger) for port, joints in joints_by_port.items()]
    raw, window = {}, {}
    for bus in buses:
        for joint in bus.joints:
            raw[joint.name] = round(bus.read_raw_output_deg(joint, samples), 3)
            window[joint.name] = round(bus.wrap_window_deg(joint), 3)
    old = robot_cfg.stand_pose_reference_data
    print(f"\n{'joint':<16} {'raw_deg':>9} {'window':>7} {'vs previous ref':>16}")
    for name, v in raw.items():
        prev = (old or {}).get("raw_deg", {}).get(name)
        d = "" if prev is None else f"{((v - prev + window[name] / 2) % window[name]) - window[name] / 2:+.2f}"
        print(f"{name:<16} {v:>9.3f} {window[name]:>7.2f} {d:>16}")
    answer = input(f"\nWrite these as the reference stand pose to {robot_cfg.stand_pose_reference}? [y/N] ")
    if answer.strip().lower() != "y":
        print("Not written.")
        return
    Path(robot_cfg.stand_pose_reference).write_text(json.dumps({
        "_comment": "Reference stand pose for robot_deploy.py's absolute calibration (RobotConfig."
                    "stand_pose_reference): each joint's raw output-side reading (deg, direction-corrected, "
                    "gear-divided, NOT calibrated) with the robot carefully placed on its stand. This pose is "
                    "the zero pose of every later power-on. Readings repeat modulo wrap_window_deg (one rotor "
                    "turn). Re-record (--record-stand-pose) after any reassembly that changes how a motor sits "
                    "on its part.",
        "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
        "samples": samples,
        "raw_deg": raw,
        "wrap_window_deg": window,
    }, indent=2) + "\n")
    logger.info("Reference stand pose written to %s", robot_cfg.stand_pose_reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="robot_config.json")
    parser.add_argument(
        "--policy", type=Path, default=None,
        help="policy.pt (TorchScript). Required unless --open-loop-ref is set.",
    )
    parser.add_argument(
        "--policy-meta", type=Path, default=None,
        help="policy.meta.json. Required unless --open-loop-ref is set.",
    )
    parser.add_argument("--log-dir", type=Path, default=Path("./logs"))
    parser.add_argument(
        "--record-stand-pose", action="store_true",
        help="Only record the reference stand pose for the absolute calibration "
             "(the config's stand_pose_reference file) and exit. Motors stay limp. "
             "Place the robot carefully on its stand first.",
    )
    parser.add_argument(
        "--keyframes", type=Path, default=None,
        help="Path to the shared keyframes clip (e.g. "
             "keyframes_forward_slow_all_joints_4x.json) matching --config's "
             "joint count and order. Required -- there is no built-in "
             "default clip.",
    )
    parser.add_argument(
        "--open-loop-ref", action="store_true",
        help="Bypass the policy and command the raw motion reference "
             "directly. Use this to capture a real-robot trace for "
             "tune_pid_isaaclab.py -- NOT for normal operation.",
    )
    parser.add_argument(
        "--max-target-step-deg", type=float, default=None,
        help="Opt-in per-step rate limiter: cap how far any joint's commanded "
             "target may move from the previous commanded target (degrees "
             "per control step). Default off. Unlike --action-smoothing it "
             "does nothing unless a single step exceeds the limit. When set "
             "below robot_config's max_step_deg it converts that safety "
             "abort into a capped command -- every clamp is logged as a "
             "'RATE LIMIT' warning, so check the log afterwards.",
    )
    parser.add_argument(
        "--allow-gain-mismatch", action="store_true",
        help="Run even when --config's kp/kd differ from the gains in the bundle's "
             "policy.meta.json (joint_gains). Only for a deliberate deploy-gain test.",
    )
    parser.add_argument(
        "--action-smoothing", type=float, default=1.0,
        help="EMA low-pass factor applied to the final decoded joint "
             "target every step, same formula as qmini_leg_env.py's "
             "cfg.action_smoothing. 1.0 (default) = off. Back to off as of "
             "2026-08-26 -- training this as a permanent part of the sim "
             "dynamics was tried at alpha=0.5 and reverted (see that cfg's "
             "comment): it suppressed genuine swing motion the same way "
             "three earlier, unrelated fix attempts did, without actually "
             "stopping the oscillation it was meant to damp. MUST match "
             "whatever cfg.action_smoothing value the loaded policy was "
             "actually trained with if this is ever turned back on --  "
             "load_and_verify_policy() warns on a mismatch against the "
             "policy's own metadata sidecar when that sidecar has the "
             "field (see export_policy_for_deployment.py).",
    )
    parser.add_argument(
        "--startup-pose", type=str, default="auto", choices=["auto", "zero", "default", "keyframe", "none"],
        help="Pose to smoothly move to after calibration, before the "
             "control loop starts. 'auto' (default) picks 'keyframe' "
             "(keyframes[0]) for --open-loop-ref, else 'default' (each "
             "joint's default_pos_deg from robot_config.json -- the same "
             "anchor pose the policy's actions are decoded relative to, "
             "and what QminiLegEnv resets each training episode to -- plus "
             "the joint's optional startup_offset_deg, the rest pose). "
             "'zero' moves to the raw calibration pose instead. 'none' "
             "skips the move (old behavior -- the first policy/reference "
             "action jumps straight from calibration pose, subject to "
             "--max-step-deg).",
    )
    parser.add_argument(
        "--stop-move-duration", type=float, default=2.0,
        help="Soft stop (press Enter while the policy runs): seconds to ramp "
             "from the last policy targets to the rest pose (default_pos_deg + "
             "startup_offset_deg), after the policy has finished the step.",
    )
    parser.add_argument(
        "--soft-stop-phases", type=str, default="0.8,1.9",
        help="Comma-separated motion_time values (s) at which a soft stop may "
             "start ramping to the rest pose: both feet down and the body roll "
             "turning around (see Deployment.soft_stop_phases).",
    )
    parser.add_argument(
        "--gamepad", type=str, default=None,
        help="Joystick device for walking policies (default: the first /dev/input/js*). "
             "Logitech F710 with its back switch on X (XInput).",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print the per-step CURRENT/TARGETS/IMU/STEP lines (the old "
             "default). Without it: one status line per second plus the "
             "warnings. The CSV and events log are the same either way.",
    )
    parser.add_argument(
        "--startup-move-duration", type=float, default=2.0,
        help="Seconds to spend ramping to --startup-pose. Extended "
             "automatically if that would require per-step moves close to "
             "--max-step-deg.",
    )
    args = parser.parse_args()

    robot_cfg = RobotConfig.load(args.config)

    if not args.record_stand_pose and args.keyframes is None:
        # walking bundles (meta "command" block) take phase and reference from
        # the gait library -- the clip is only needed for step-in-place runs
        walking_meta = False
        if args.policy_meta and not args.open_loop_ref:
            try:
                walking_meta = "command" in json.loads(Path(args.policy_meta).read_text())
            except (OSError, ValueError):
                walking_meta = False
        if not walking_meta:
            parser.error("--keyframes is required (except with --record-stand-pose or a walking policy bundle).")
    if args.record_stand_pose:
        rec_logger = logging.getLogger("robot_deploy.record")
        rec_logger.addHandler(logging.StreamHandler(sys.stdout)); rec_logger.setLevel(logging.INFO)
        record_stand_pose(robot_cfg, rec_logger)
        return

    # Single logger for the whole run, set up once here -- Deployment no
    # longer creates its own (see setup_logging()'s propagate=False note:
    # having two independently-configured loggers in this hierarchy was
    # exactly why every message after Deployment was constructed used to
    # print to the console twice).
    logger, csv_writer, csv_file, csv_path = setup_logging(args.log_dir)
    logger.info("Logging control loop to %s", csv_path)

    deployment = None
    try:
        policy_joint_order = None
        residual_library = None
        if args.open_loop_ref:
            if args.policy or args.policy_meta:
                logger.info("--open-loop-ref set: ignoring --policy/--policy-meta, the policy will not be called.")
            policy = None
        else:
            if not args.policy or not args.policy_meta:
                parser.error("--policy and --policy-meta are required unless --open-loop-ref is set.")
            policy, meta = load_and_verify_policy(
                args.policy, args.policy_meta, robot_cfg, logger,
                action_smoothing=args.action_smoothing,
                allow_gain_mismatch=args.allow_gain_mismatch,
            )
            policy_joint_order = meta["joint_order"]
            if meta.get("action_mode") == "residual":
                lib_file = (meta.get("command") or {}).get("library_file")
                if not lib_file:
                    parser.error("residual-action policy meta has no command.library_file")
                residual_library = args.policy.parent / lib_file
                want = meta["command"].get("library_sha256")
                got = hashlib.sha256(residual_library.read_bytes()).hexdigest()
                if want and got != want:
                    raise PolicyMismatchError(f"{residual_library} sha256 {got} != meta {want} -- copy the whole bundle")

        deployment = Deployment(
            robot_cfg, policy, logger, csv_writer, csv_file,
            policy_joint_order=policy_joint_order,
            keyframes_path=args.keyframes, open_loop_ref=args.open_loop_ref,
            startup_pose=args.startup_pose, startup_move_duration=args.startup_move_duration,
            action_smoothing=args.action_smoothing,
            max_target_step_deg=args.max_target_step_deg,
            stop_move_duration=args.stop_move_duration,
            soft_stop_phases=tuple(float(v) for v in args.soft_stop_phases.split(",")),
            command_meta=(meta.get("command") if not args.open_loop_ref else None),
            gamepad_device=args.gamepad,
            reference_library=residual_library,
            action_clip=float(meta.get("action_clip", 1.0)) if not args.open_loop_ref else 1.0,
            verbose=args.verbose,
        )
        deployment.startup_sequence()
        deployment.run()
    except SafetyAbort:
        logger.error("Exiting after safety abort. Motors have been released.")
        sys.exit(1)
    except imu_sensor.ImuTelemetryFault as e:
        # Not a SafetyAbort subclass (imu_sensor.py is standalone, doesn't
        # depend on this file's class hierarchy) but the same kind of
        # event -- corrupted sensor telemetry, not a code bug. Motors are
        # already released via Deployment.run()'s finally block regardless
        # of which except clause catches this; this just logs it clearly
        # instead of falling through to the generic "unhandled exception"
        # path below.
        #
        # Added 2026-09-23: dump the raw diagnostics and the rolling
        # mismatch-history that led up to this (see ImuDiagnostics /
        # DIAGNOSTIC LOGGING in imu_sensor.py's module docstring) and write
        # a best-effort CSV row for the fatal read -- otherwise this exact
        # read (the one that actually matters for diagnosing WHY) never
        # appears anywhere: it fires inside build_obs(), before that step's
        # normal _log_step() call would have happened.
        diag = getattr(e, "diagnostics", None)
        history = getattr(e, "mismatch_history", None)
        if diag is not None:
            logger.error(
                "IMU fault diagnostics: accel_chip=(%.3f, %.3f, %.3f) m/s^2 "
                "(norm=%.3f, expect ~9.81) gyro_chip=(%.4f, %.4f, %.4f) rad/s "
                "accel_read_ms=%.2f gyro_read_ms=%.2f accel_retries=%d gyro_retries=%d",
                diag.accel_chip_mps2[0], diag.accel_chip_mps2[1], diag.accel_chip_mps2[2],
                diag.accel_norm_mps2,
                diag.gyro_chip_rads[0], diag.gyro_chip_rads[1], diag.gyro_chip_rads[2],
                diag.accel_read_ms, diag.gyro_read_ms,
                diag.accel_read_retries, diag.gyro_read_retries,
            )
        if history:
            logger.error(
                "IMU mismatch buildup (mismatch_deg vs. plausible_deg, oldest first): %s",
                ["%.1f/%.1f" % (m, p) for m, p in history],
            )
        # The best-effort diagnostic CSV row is written inside run()'s own
        # try/except, BEFORE its finally: block closes self.csv_file -- by
        # the time control reaches here that file is already closed, so
        # there's nothing left to do for it at this point (see the
        # build_obs() call site in run()).
        logger.error("Exiting after IMU telemetry fault: %s. Motors have been released.", e)
        sys.exit(1)
    except Exception:
        logger.exception("Unhandled exception -- motors released via finally block.")
        raise
    finally:
        if not csv_file.closed:
            csv_file.close()


if __name__ == "__main__":
    main()
