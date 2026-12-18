#!/usr/bin/env python3
"""
imu_sensor.py

Shared IMU reading + axis-remap code for the Adafruit LSM6DSOX + LIS3MDL
board (Adafruit product 4517: https://www.adafruit.com/product/4517),
connected via I2C to the Raspberry Pi running robot_deploy.py.

Both robot_deploy.py (the real control loop) and imu_calibration_check.py
(the standalone verification tool) import THIS module rather than talking
to the sensor directly, so they're guaranteed to agree on the exact same
reading/remap code path -- if you ever change the axis remap, both stay in
sync automatically.

WHAT THIS PROVIDES
-------------------
  - Raw chip-frame accelerometer (m/s^2) and gyroscope (rad/s) reads from
    the LSM6DSOX. The LIS3MDL magnetometer on the same board isn't used --
    yaw heading isn't needed for a "keep the body level" balance reward,
    only tilt, which the accelerometer already gives you.
  - A configurable axis remap from the chip's own silkscreen-labeled X/Y/Z
    to the robot's base_link frame (whatever qmini_urdf-2legs.usda calls
    "forward"/"left"/"up" for the articulation in Isaac Lab).
  - read_robot_frame(), returning (gravity_dir, ang_vel_rad_s) already
    remapped, matching QminiLegEnv._get_observations()'s
    (projected_gravity_b, root_ang_vel_b) exactly -- including the sign
    flip needed to turn a raw accelerometer reading (which points AWAY
    from gravity when at rest -- it measures the reaction force holding
    the sensor up, not gravity itself) into a gravity DIRECTION vector
    (which points the way gravity actually pulls, i.e. down, when level).

AXIS_REMAP DERIVATION -- confirmed against Isaac Sim, NOT yet against real hardware
-------------------------------------------------------------------------------------
base_link's actual local frame, per inspecting its axis gizmo in Isaac Sim
(qmini_urdf-2legs.usda): +X points toward the LEFT leg, +Y points toward
the REAR, +Z is up. This is NOT the ROS-style "X forward, Y left"
convention an earlier version of this file assumed -- it's rotated 90 deg
from that about Z.

Per your IMU mounting note: chip X+ = robot's rear, chip Y+ = towards the
right leg, chip Z+ = up. Matching physical directions between the two
frames (chip X+ / base Y+ both = "rear"; chip Y+ = "right" = the opposite
physical direction to base X+ = "left"; chip Z+ / base Z+ both = "up")
gives:

    base_X (points left)  = -chip_Y   (chip Y+ = right = -base_X)
    base_Y (points rear)  = +chip_X   (chip X+ = rear = +base_Y)
    base_Z (points up)    = +chip_Z

This is a proper rotation (a 90 deg rotation about Z, determinant +1 --
not a reflection), which is what you'd expect from a rigid IMU mount, so
the derivation is at least internally consistent. It has NOT been
independently verified against the real sensor yet, though -- before
trusting it for a real balance policy:

  1. Run imu_calibration_check.py and physically tilt the real robot in
     known directions (nose down, right side down, yaw rotation), and
     check the printed remapped output moves the way this derivation
     predicts (see that script's per-step hints).
  2. Only then trust AXIS_REMAP for a real balance policy -- a wrong sign
     here won't crash anything or throw an error, it'll just make the
     policy actively push the robot the WRONG way the instant it starts
     to tip, which is worse than having no balance behavior at all.

DIAGNOSTIC LOGGING (added 2026-09-23)
--------------------------------------
Investigating repeated ImuTelemetryFault hits during the step-in-place
policy (2026-09-22 hardware runs -- 4 of 5 attempts on the step-limit-
penalty checkpoint ended this way, one after 3 full gait cycles), after
ruling out I2C bus corruption once before (the reasoning that originally
motivated MCP2221 as a fix, then reverted when smoothing/error-checking
alone seemed to resolve it) -- worth re-litigating now that the policy
commands much more motor motion than the standing policy did. Two
DIFFERENT candidate mechanisms this can't tell apart without raw data:
  1. I2C bus corruption (electrical noise on SDA/SCL coupled in from motor
     PWM switching or ground bounce) -- would show up as READ FAILURES
     (exceptions from the I2C transaction itself) or as accel/gyro values
     that jump to physically implausible numbers between consecutive
     reads, then jump back.
  2. Genuine sensor-referred noise or real mechanical vibration -- the
     LSM6DSOX has no magnetometer in use (yaw isn't read), so it isn't
     magnetically sensitive the way a compass would be; a nearby motor's
     field is far more likely to affect this IMU via EMI coupled into the
     sensor's analog front-end/ground rather than "magnetism" pulling on
     the MEMS structure directly -- but that mechanism would ALSO show up
     as noisy-but-plausible values, not a comms failure, so it's not
     distinguishable from "the robot is genuinely shaking more now" by
     symptom alone. A real, repeating ~6-7deg tilt bump at the same gait
     phase every cycle (seen in the 2026-09-22 logs) is consistent with
     either: real mechanical vibration hitting the accelerometer's
     translational-acceleration blind spot particularly hard at that
     phase, OR EMI that happens to correlate with whatever the motors are
     doing at that phase (e.g. peak current draw during a fast joint
     move).
`ImuSensor.read()` now retries each of the two I2C transactions
(acceleration, gyro) a couple of times before giving up, and always
records the raw chip-frame values, per-transaction timing, and retry
counts on `self.last_diagnostics` (an `ImuDiagnostics`, see below) --
whether or not anything looks wrong -- so a post-hoc CSV can show exactly
what the sensor reported in the reads immediately before any fault, not
just the summary message. `ImuTelemetryFault` now also carries the
diagnostics AND a short rolling history of the mismatch/plausible-degree
trend (`mismatch_history`) from the sustained-mismatch window that
triggered it, attached as `.diagnostics` / `.mismatch_history`, so the
exact buildup is visible in the log even for the one read that never made
it into a normal CSV row (the exception fires INSIDE build_obs(), before
that step's row would otherwise be written -- see robot_deploy.py's
exception handler, which now writes a best-effort final row instead of
losing that read).
  - accel_norm_mps2 hovering near 9.81 with the fault present points at a
    real physical event or a subtle correction-weight/threshold issue, not
    a comms failure (garbled I2C reads for THIS sensor's protocol tend to
    produce grossly implausible magnitudes, not ones near the true value).
  - accel_read_retries/gyro_read_retries > 0 on the runs that fault (even
    if the read ultimately succeeded) is direct evidence for bus
    corruption; 0 retries throughout points away from it.
  - A large, sudden jump in raw accel_chip/gyro_chip between two
    consecutive logged reads (not a smooth ramp) is the signature of a
    genuinely corrupted single sample, comms or otherwise -- a smooth
    ramp building up over several reads before the fault is more
    consistent with a real, if brief, mechanical event.

WIRING: Raspberry Pi native GPIO vs. MCP2221 USB-to-I2C (product 4471)
--------------------------------------------------------------------------
This module uses Blinka's portable `board`/`busio` API, so the actual
sensor-reading code below is IDENTICAL either way -- Blinka picks the
backend from the BLINKA_MCP2221 environment variable (set automatically
below, before `import board`, so this "just works" once the adapter is
plugged in). Switching between the two needs no code changes, only setup:

  Native Pi GPIO I2C (original wiring):
    pip3 install adafruit-blinka adafruit-circuitpython-lsm6ds
    Enable I2C: raspi-config -> Interface Options -> I2C.

  MCP2221 USB-to-I2C bridge (Adafruit product 4471 -- moves the IMU off
  the Pi's onboard I2C entirely, the fix for I2C corruption coupling in
  from motor PWM noise/grounding, see ImuTelemetryFault's docstring).
  Identify yours first with `lsusb` -- Microchip's MCP2221(a) reports as
  04d8:00dd; if you get a different adapter later, adjust the VID:PID and
  BLINKA_* variable to match (Blinka supports several USB bridges, e.g.
  FT232H uses 0403:6014 and BLINKA_FT232H instead):
    pip3 install adafruit-blinka adafruit-circuitpython-lsm6ds hidapi
    (MCP2221 is a USB HID device, not a libusb one like FT232H -- hidapi
    is Blinka's dependency for talking to it, no pyftdi/libusb needed.)
    Udev rule so it's usable without root -- create
    /etc/udev/rules.d/99-mcp2221.rules containing:
        SUBSYSTEM=="usb", ATTRS{idVendor}=="04d8", ATTRS{idProduct}=="00dd", GROUP="plugdev", MODE="0666"
    then: sudo udevadm control --reload-rules && sudo udevadm trigger
    (unplug/replug the adapter after this). Make sure your user is in the
    `plugdev` group (or adjust GROUP= above), or just use MODE="0666" as
    shown, which Adafruit's own guides use for simplicity.
    Wire the IMU's SCL/SDA/GND/VIN to the breakout's labeled SCL/SDA/GND/
    3V3 (or 5V, check the LSM6DSOX+LIS3MDL board's supported range) pins.

  One thing to watch either way: USB-bridged I2C has meaningfully higher
  per-transaction latency than native GPIO I2C (USB round-trip overhead).
  IMU read time isn't currently broken out in robot_deploy.py's
  policy_ms/bus_ms timing log (it happens inside build_obs(), before
  policy_ms starts timing) -- if control-loop overrun becomes a concern
  again after switching, that's a place worth adding visibility, since
  right now it's silently part of the unaccounted loop time.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Optional, Sequence

# Must be set before `import board` -- Blinka reads this at import time to
# decide whether to talk to the Pi's native GPIO or bridge through an
# MCP2221 USB-to-I2C adapter (Adafruit product 4471, confirmed via `lsusb`
# as 04d8:00dd Microchip MCP2221(a)). setdefault (not a plain assignment)
# so an explicit BLINKA_MCP2221 already set in the shell -- e.g. "0" to
# force native GPIO -- still wins over this default.
# os.environ.setdefault("BLINKA_MCP2221", "1")

try:
    import board
    import busio
    from adafruit_lsm6ds.lsm6dsox import LSM6DSOX
    _IMU_LIB_AVAILABLE = True
except ImportError as e:  # pragma: no cover - depends on target machine
    _IMU_LIB_AVAILABLE = False
    _IMU_IMPORT_ERROR = e

# Default LSM6DSOX I2C address on the Adafruit 4517 board. The board's SDO
# pin can be pulled high to switch to 0x6B if you need a second IMU (or a
# conflicting device) on the same bus -- pass address=0x6B in that case.
DEFAULT_LSM6DSOX_ADDRESS = 0x6A

# (source_index_into_chip_xyz, sign) for each of base_link's own (X, Y, Z)
# axes -- X points toward the LEFT leg, Y points toward the REAR, Z is up
# (confirmed in Isaac Sim, see the derivation in the module docstring
# above). NOT yet verified against the real sensor -- run
# imu_calibration_check.py before trusting this.
AXIS_REMAP: list[tuple[int, float]] = [
    (1, -1.0),  # base_link X (left) = -chip Y  (chip Y+ is towards the right leg)
    (0, 1.0),   # base_link Y (rear) =  chip X  (chip X+ is the robot's rear)
    (2, 1.0),   # base_link Z (up)   =  chip Z
]


def remap_to_robot_frame(chip_xyz: Sequence[float], axis_remap=AXIS_REMAP) -> list[float]:
    """Reorders/flips a 3-vector from the IMU chip's own frame into the
    robot's base_link frame, per `axis_remap`."""
    return [sign * chip_xyz[idx] for idx, sign in axis_remap]


def mount_correction_matrix(pitch_deg: float = 0.0, roll_deg: float = 0.0) -> list[list[float]]:
    """Small fixed rotation (robot frame) that removes an IMU mounting tilt.

    Added 2026-10-04: on the level stand the IMU read pitch -0.9 / roll +1.0
    while a phone on the robot's top read ~2-3 deg BACKWARD; separately the
    log viewer's foot-in-world pitch read -2.5 deg with feet flat. The chip
    is not mounted parallel to base_link.

    Applied to accel and gyro after axis remap, so the reported pitch
    (asin(gravity_dir y), + = leaning back) increases by pitch_deg and roll
    (asin(gravity_dir x), + = leaning left) by roll_deg, to first order.
    I.e. pitch_deg = true pitch - IMU pitch, measured with the robot at a
    known attitude."""
    p, r = math.radians(pitch_deg), math.radians(-roll_deg)
    rx = [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]]
    ry = [[math.cos(r), 0.0, math.sin(r)], [0.0, 1.0, 0.0], [-math.sin(r), 0.0, math.cos(r)]]
    return [[sum(ry[i][k] * rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _apply(m, v):
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


class ImuTelemetryFault(RuntimeError):
    """Raised when the accelerometer disagrees with the gyroscope about how
    much the robot has rotated, PERSISTENTLY across several consecutive
    reads -- consistent with an actually broken/disconnected sensor, not
    the normal brief disagreement any single accelerometer reading has
    during a real shock or sudden deceleration (see read_robot_frame()'s
    complementary filter, which absorbs those on its own without needing
    to raise this). Mirrors robot_deploy.py's MotorBus._validate_reading /
    TelemetryFaultError, which catches the analogous problem for motor
    position readings."""


# Per-step accelerometer/gyro consistency threshold -- see
# read_robot_frame(). A rotation of `angle` over `dt` seconds needs an
# average angular rate of angle/dt -- GRAVITY_JUMP_MARGIN allows the
# accelerometer-implied rate to exceed the gyro's own reading by this
# factor before that single step counts as a "mismatch" (which only turns
# into an ImuTelemetryFault after SUSTAINED_MISMATCH_STEPS in a row -- see
# below), and GRAVITY_JUMP_SLACK_DEG is an absolute floor (so accelerometer
# noise near zero gyro rate, e.g. while genuinely standing still, never
# counts as a mismatch).
GRAVITY_JUMP_MARGIN = 5.0
# TEMPORARILY LOOSENED 15.0 -> 20.0 on 2026-09-23, for DATA GATHERING only,
# not as a fix -- see the module docstring's DIAGNOSTIC LOGGING section.
# 2026-09-22 hardware logs (8 independent runs, both before and after this
# change was written) show a real, phase-locked disturbance around
# motion_time~1.0-1.2s in the step-in-place gait (same phase as the
# pre-step-limit-penalty hip-roll snap): per-step mismatch_deg during it
# runs ~17-34deg against a plausible_deg ceiling that was ~16-23deg at
# GRAVITY_JUMP_SLACK_DEG=15 -- right on the boundary, which is why some
# encounters with it tripped the fault and others (e.g. the 3-full-cycle
# run) self-recovered without tripping. +5deg gives real headroom for that
# specific, already-characterized event (confirmed NOT sensor corruption:
# zero I2C retries and a physically-plausible accel magnitude throughout,
# see imu_fault_diagnosis_2026-09-22 notes) without touching
# GRAVITY_JUMP_MARGIN's gyro-rate-scaled term at all. The actual fix is
# reducing the disturbance itself (hip-roll/ankle excursion at this gait
# phase), not this -- REVERT to 15.0 once that lands; this value is
# calibrated to today's specific bad gait, not a general safety margin.
#
# RAISED 20.0 -> 35.0 on 2026-10-05 (user-approved). With the rope loose
# (margin13 bundle, hard feet) the robot sways sideways at ~0.45 g: the
# accel-only "tilt" swings +-25..35 deg while the gyro-filtered roll stays
# within +-6 deg, |a| ~10.8 m/s^2, zero I2C retries -- real linear
# acceleration, not a broken sensor, yet 4 of 9 runs that day ended in
# ImuTelemetryFault. Replayed against all 117 logged runs: at 35 the
# longest run of consecutive mismatches is 4 (needs 8). A gross sensor
# failure still trips it, and robot_deploy.py now has a real fall guard
# (TiltExceeded, robot_config max_tilt_deg on the filtered estimate).
GRAVITY_JUMP_SLACK_DEG = 35.0

# How many CONSECUTIVE per-step mismatches (see above) before
# read_robot_frame() gives up and raises ImuTelemetryFault instead of
# continuing to filter through it. 5 steps = 100ms at the 20ms control
# rate this was tuned against -- real shocks/decelerations resolve much
# faster than that (both incidents that motivated this design, 2026-08-16,
# were single-step mismatches immediately preceded and followed by
# consistent readings); a mismatch that persists past this is much more
# likely a genuinely broken/disconnected sensor.
# TEMPORARILY LOOSENED 5 -> 8 on 2026-09-23, alongside GRAVITY_JUMP_SLACK_DEG
# -- same reasoning, same revert plan (see that field's comment). 8 steps =
# 160ms, vs the 100ms this was originally tuned against; the real disturbance
# this is being loosened for lasts roughly 5-7 consecutive marginal reads
# before self-resolving (per the 2026-09-22 logs), so 8 gives it room to
# recover on its own most of the time while still catching anything that
# stays mismatched meaningfully longer than that (more consistent with an
# actually broken sensor than a bounded gait-phase event).
SUSTAINED_MISMATCH_STEPS = 8

# Complementary filter weight: how much each new accelerometer reading
# corrects the gyro-propagated gravity_dir estimate, per step. Small on
# purpose -- a raw accelerometer only measures gravity direction correctly
# when the sensor isn't accelerating translationally, which is violated by
# ANY shock or sudden deceleration (a real, unavoidable event on a real
# robot: footstep impacts during actual standing/walking will cause this
# too, not just manual handling). The gyro has no such blind spot (it
# measures rotation directly), so it carries the estimate through those
# moments; the accelerometer's job is just to correct long-term gyro drift
# during otherwise-quiet periods. 0.02 per 20ms step is roughly a 1-second
# correction time constant (dt/weight) -- fast enough to track real gyro
# bias over a run, slow enough that a single bad/shock-corrupted sample
# only nudges the estimate a little instead of defining it outright.
ACCEL_CORRECTION_WEIGHT = 0.02

# Longest gap between reads the gyro propagation is trusted over. Added
# 2026-10-12: after a 38 s soft-stop hold without IMU reads, the first read
# integrated that instant's gyro sample over the whole 38 s and reported
# pitch -26 deg (robot actually at +2); the 1 s accelerometer correction
# needed ~0.8 s to undo it and the restarted policy, believing it was
# falling forward, threw the robot over backwards. Past this gap the filter
# re-bootstraps from the accelerometer, like the very first read. Normal
# reads are 20 ms apart; the worst logged loop overrun is ~92 ms.
MAX_PROPAGATION_DT_S = 0.25


def _rotate_vector_by_gyro(v, gyro_rad_s, dt):
    """Propagates a WORLD-fixed vector `v` (expressed in the body/sensor
    frame -- e.g. gravity_dir) forward by `dt` seconds of rotation at
    `gyro_rad_s` (the body's own measured angular velocity, body frame).

    Uses Rodrigues' rotation formula with the gyro reading NEGATED -- a
    world-fixed vector expressed in a frame that's itself rotating at +omega
    appears, from inside that frame, to rotate at -omega (standard rotating
    -frame kinematics: d(v_body)/dt = -omega x v_body). Verified numerically
    against a full rotation-matrix reference before relying on it here --
    easy to get backwards, and a sign error would make the filter track
    rotation in the wrong direction rather than fail loudly.
    """
    wx, wy, wz = -gyro_rad_s[0], -gyro_rad_s[1], -gyro_rad_s[2]
    mag = math.sqrt(wx * wx + wy * wy + wz * wz)
    if mag < 1e-9:
        return list(v)
    angle = mag * dt
    kx, ky, kz = wx / mag, wy / mag, wz / mag
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    k_cross_v = (ky * v[2] - kz * v[1], kz * v[0] - kx * v[2], kx * v[1] - ky * v[0])
    k_dot_v = kx * v[0] + ky * v[1] + kz * v[2]
    k = (kx, ky, kz)
    return [v[i] * cos_a + k_cross_v[i] * sin_a + k[i] * k_dot_v * (1 - cos_a) for i in range(3)]


@dataclass
class ImuReading:
    accel_robot_mps2: list  # [x, y, z], base_link frame, m/s^2 (raw accelerometer, NOT gravity-direction)
    gyro_robot_rads: list   # [x, y, z], base_link frame, rad/s
    accel_chip_mps2: list   # raw, chip frame -- kept for diagnostics/calibration
    gyro_chip_rads: list    # raw, chip frame -- kept for diagnostics/calibration
    accel_read_ms: float = 0.0
    gyro_read_ms: float = 0.0
    accel_read_retries: int = 0
    gyro_read_retries: int = 0


@dataclass
class ImuDiagnostics:
    """Snapshot of everything read_robot_frame() knew about its most recent
    call -- see the module docstring's DIAGNOSTIC LOGGING section for why
    this exists and how to read it. Populated on EVERY call, whether or not
    a mismatch/fault occurred, so robot_deploy.py can log it unconditionally
    (via ImuSensor.last_diagnostics) rather than only on failure."""
    accel_chip_mps2: list
    gyro_chip_rads: list
    accel_robot_mps2: list
    accel_norm_mps2: float          # should hover ~9.81 at rest/mild motion
    accel_read_ms: float
    gyro_read_ms: float
    accel_read_retries: int
    gyro_read_retries: int
    dt_s: float
    mismatch_deg: float
    plausible_deg: float
    consecutive_mismatches: int


class ImuSensor:
    """Wraps an Adafruit LSM6DSOX (product 4517) over I2C."""

    def __init__(self, address: Optional[int] = None, axis_remap=AXIS_REMAP,
                 mount_pitch_deg: float = 0.0, mount_roll_deg: float = 0.0):
        if not _IMU_LIB_AVAILABLE:
            raise RuntimeError(
                f"Adafruit CircuitPython IMU libraries could not be imported "
                f"({_IMU_IMPORT_ERROR}). On the Raspberry Pi, install with: "
                f"pip3 install adafruit-blinka adafruit-circuitpython-lsm6ds "
                f"-- and make sure I2C is enabled (raspi-config -> Interface "
                f"Options -> I2C)."
            )
        self.axis_remap = axis_remap
        # Gyro bias (rad/s, robot frame, after remap + mount correction),
        # subtracted from every read -- see calibrate_gyro_bias().
        self.gyro_bias_rads = [0.0, 0.0, 0.0]
        self.mount_pitch_deg = mount_pitch_deg
        self.mount_roll_deg = mount_roll_deg
        self._mount = mount_correction_matrix(mount_pitch_deg, mount_roll_deg)
        i2c = busio.I2C(board.SCL, board.SDA)
        self.sensor = LSM6DSOX(i2c, address=address or DEFAULT_LSM6DSOX_ADDRESS)

        # State for read_robot_frame()'s complementary filter + sustained-
        # mismatch check -- see ImuTelemetryFault and ACCEL_CORRECTION_WEIGHT.
        self._filtered_gravity_dir = None
        self._last_read_time = None
        self._consecutive_mismatches = 0

        # Diagnostic state -- see the module docstring's DIAGNOSTIC LOGGING
        # section. last_diagnostics is refreshed on every read_robot_frame()
        # call (success or fault); _mismatch_history is a short ring buffer
        # of (mismatch_deg, plausible_deg) so ImuTelemetryFault can carry the
        # buildup that led to it, not just the final reading.
        self.last_diagnostics: Optional["ImuDiagnostics"] = None
        self._mismatch_history: list = []
        self._MISMATCH_HISTORY_LEN = SUSTAINED_MISMATCH_STEPS + 5

    # Retries for a single I2C transaction (acceleration OR gyro) before
    # giving up -- see the module docstring's DIAGNOSTIC LOGGING section.
    # Small on purpose: this is diagnostic instrumentation (so
    # accel_read_retries/gyro_read_retries can reveal bus flakiness even
    # when a read eventually succeeds), not a fix -- if THIS ends up masking
    # a real problem 1-2 retries deep, that's exactly the signal to go look
    # at raising it or fixing the bus itself, not silently retrying forever.
    _READ_RETRIES = 2
    _READ_RETRY_DELAY_S = 0.0005

    def _read_with_retry(self, prop_name: str):
        """Reads self.sensor.<prop_name> (an adafruit_lsm6ds I2C-backed
        property), retrying on any exception up to _READ_RETRIES times.
        Returns (value_as_list, elapsed_ms, retry_count). Re-raises the last
        exception if every attempt fails -- a real comms failure should
        still stop the control loop, not be silently swallowed."""
        last_exc = None
        for attempt in range(self._READ_RETRIES + 1):
            t0 = time.perf_counter()
            try:
                value = list(getattr(self.sensor, prop_name))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return value, elapsed_ms, attempt
            except Exception as exc:  # noqa: BLE001 -- any I2C/bus exception counts
                last_exc = exc
                if attempt < self._READ_RETRIES:
                    time.sleep(self._READ_RETRY_DELAY_S)
        raise RuntimeError(
            f"IMU I2C read of '{prop_name}' failed {self._READ_RETRIES + 1} times in a "
            f"row (last error: {last_exc!r}) -- treating as a real communication failure, "
            f"not retrying further."
        ) from last_exc

    def read(self) -> ImuReading:
        # adafruit_lsm6ds reports .acceleration in m/s^2 and .gyro in
        # rad/s (SI units, per the library's own docstrings) -- if your
        # installed version differs, imu_calibration_check.py's at-rest
        # sanity check (accel magnitude should read ~9.81 m/s^2, gyro
        # near 0) will make a unit mismatch obvious immediately.
        #
        # Read as two SEPARATE, individually-timed/retried I2C transactions
        # (not a combined burst read) -- see _read_with_retry and the
        # module docstring's DIAGNOSTIC LOGGING section: this is what lets
        # accel_read_ms/gyro_read_ms and the two retry counts distinguish
        # which transaction (if either) is actually struggling.
        accel_chip, accel_ms, accel_retries = self._read_with_retry("acceleration")
        gyro_chip, gyro_ms, gyro_retries = self._read_with_retry("gyro")

        return ImuReading(
            accel_robot_mps2=_apply(self._mount, remap_to_robot_frame(accel_chip, self.axis_remap)),
            gyro_robot_rads=[g - b for g, b in zip(_apply(self._mount, remap_to_robot_frame(gyro_chip, self.axis_remap)),
                                                   self.gyro_bias_rads)],
            accel_chip_mps2=accel_chip,
            gyro_chip_rads=gyro_chip,
            accel_read_ms=accel_ms,
            gyro_read_ms=gyro_ms,
            accel_read_retries=accel_retries,
            gyro_read_retries=gyro_retries,
        )

    def calibrate_gyro_bias(self, logger=None, samples: int = 100, period_s: float = 0.01,
                            max_std_dps: float = 0.5, max_abs_dps: float = 5.0,
                            fallback_dps: Optional[Sequence[float]] = None) -> list:
        """Measure the gyro bias with the robot STILL (on its stand, motors
        limp) and subtract it from every later read. The complementary filter
        turns a gyro bias b into a constant tilt error of b x (dt / weight) =
        b x 1 s, so an uncorrected bias shows up as an IMU "mount" offset
        (2026-12-18: robot x +1.07 / y +0.32 / z +0.72 deg/s -> pitch read
        1.07 deg forward, roll 0.32 left). If the robot moves (per-axis std
        above max_std_dps) or the bias is implausible, fallback_dps (robot
        frame, deg/s) is used instead, or no correction. Returns the bias
        used, deg/s. Resets the filter."""
        log = logger.info if logger else print
        warn = logger.warning if logger else print
        self.gyro_bias_rads = [0.0, 0.0, 0.0]
        rows = []
        for _ in range(samples):
            rows.append(self.read().gyro_robot_rads)
            time.sleep(period_s)
        n = len(rows)
        mean = [sum(r[i] for r in rows) / n for i in range(3)]
        std = [math.sqrt(sum((r[i] - mean[i]) ** 2 for r in rows) / n) for i in range(3)]
        mean_dps = [math.degrees(v) for v in mean]
        std_dps = [math.degrees(v) for v in std]
        if max(std_dps) <= max_std_dps and max(abs(v) for v in mean_dps) <= max_abs_dps:
            bias_dps = mean_dps
            log("IMU gyro bias measured (robot still, %d reads): x %+.3f y %+.3f z %+.3f deg/s "
                "(std %.2f/%.2f/%.2f) -- subtracted from now on" % (n, *mean_dps, *std_dps))
        elif fallback_dps is not None:
            bias_dps = [float(v) for v in fallback_dps]
            warn("IMU gyro bias NOT measured (moving or implausible: mean %+.2f/%+.2f/%+.2f std %.2f/%.2f/%.2f "
                 "deg/s) -- using the config fallback %+.2f/%+.2f/%+.2f deg/s" % (*mean_dps, *std_dps, *bias_dps))
        else:
            bias_dps = [0.0, 0.0, 0.0]
            warn("IMU gyro bias NOT measured (moving or implausible: mean %+.2f/%+.2f/%+.2f std %.2f/%.2f/%.2f "
                 "deg/s) and no fallback -- no correction" % (*mean_dps, *std_dps))
        self.gyro_bias_rads = [math.radians(v) for v in bias_dps]
        self.reset_filter()
        return bias_dps

    def reset_filter(self):
        """Forget the filtered gravity estimate: the next read bootstraps from
        the accelerometer (call before (re)starting a policy after a pause)."""
        self._filtered_gravity_dir = None
        self._last_read_time = None
        self._consecutive_mismatches = 0

    def read_robot_frame(self):
        """Returns (gravity_dir, ang_vel_rad_s), matching
        QminiLegEnv._get_observations()'s (projected_gravity_b,
        root_ang_vel_b) exactly: gravity_dir is a unit vector pointing the
        way gravity pulls (down when level), NOT the raw accelerometer
        reading (which points the opposite way at rest -- see the module
        docstring).

        gravity_dir is a COMPLEMENTARY-FILTERED estimate, not the raw
        per-sample accelerometer reading: each step, the previous estimate
        is propagated forward using ONLY the gyroscope (immune to linear
        acceleration), then nudged gently toward the new raw accelerometer
        reading (ACCEL_CORRECTION_WEIGHT). This matters because a raw
        accelerometer only measures gravity direction correctly when the
        sensor isn't accelerating translationally -- which briefly fails
        during ANY shock or sudden deceleration, including completely
        normal ones (a footstep impact during real standing/walking, not
        just someone tilting the robot by hand). Trusting each raw sample
        outright (this function's original implementation) meant every one
        of those normal events looked identical to real sensor corruption.
        ang_vel_rad_s is NOT filtered -- the gyro is directly trustworthy
        (no translational-acceleration blind spot), so there's nothing to
        correct."""
        r = self.read()
        norm = math.sqrt(sum(a * a for a in r.accel_robot_mps2))
        if norm < 1e-6:
            # Sensor gave an all-zero reading (comms failure) -- fall back
            # to "level" rather than dividing by ~0 and returning garbage.
            accel_gravity_dir = [0.0, 0.0, -1.0]
        else:
            accel_gravity_dir = [-a / norm for a in r.accel_robot_mps2]

        now = time.perf_counter()

        accel_norm = math.sqrt(sum(a * a for a in r.accel_robot_mps2))

        if self._last_read_time is not None and now - self._last_read_time > MAX_PROPAGATION_DT_S:
            self._filtered_gravity_dir = None   # stale: see MAX_PROPAGATION_DT_S
            self._consecutive_mismatches = 0

        if self._filtered_gravity_dir is None:
            # First reading ever -- no prior estimate to propagate, and no
            # dt to propagate it over. Bootstrap by trusting the raw
            # reading outright (reasonable: startup_sequence() calibrates
            # with the robot held still).
            self._filtered_gravity_dir = accel_gravity_dir
            self._last_read_time = now
            self.last_diagnostics = ImuDiagnostics(
                accel_chip_mps2=r.accel_chip_mps2, gyro_chip_rads=r.gyro_chip_rads,
                accel_robot_mps2=r.accel_robot_mps2, accel_norm_mps2=accel_norm,
                accel_read_ms=r.accel_read_ms, gyro_read_ms=r.gyro_read_ms,
                accel_read_retries=r.accel_read_retries, gyro_read_retries=r.gyro_read_retries,
                dt_s=0.0, mismatch_deg=0.0, plausible_deg=0.0, consecutive_mismatches=0,
            )
            return list(self._filtered_gravity_dir), r.gyro_robot_rads

        dt = now - self._last_read_time
        self._last_read_time = now

        gyro_predicted_dir = _rotate_vector_by_gyro(self._filtered_gravity_dir, r.gyro_robot_rads, dt)

        # Sustained-mismatch check: does the raw accelerometer disagree
        # with where the gyro says we ended up? A LONE mismatch is
        # expected/normal (see docstring above) and the filter blend below
        # absorbs it on its own -- this only raises once it persists for
        # SUSTAINED_MISMATCH_STEPS in a row, which a real shock shouldn't
        # do but a genuinely broken sensor would.
        gyro_mag_rads = math.sqrt(sum(g * g for g in r.gyro_robot_rads))
        cos_angle = max(-1.0, min(1.0, sum(a * b for a, b in zip(accel_gravity_dir, gyro_predicted_dir))))
        mismatch_deg = math.degrees(math.acos(cos_angle))
        plausible_deg = math.degrees(gyro_mag_rads * dt) * GRAVITY_JUMP_MARGIN + GRAVITY_JUMP_SLACK_DEG

        self._mismatch_history.append((mismatch_deg, plausible_deg))
        if len(self._mismatch_history) > self._MISMATCH_HISTORY_LEN:
            self._mismatch_history.pop(0)

        self.last_diagnostics = ImuDiagnostics(
            accel_chip_mps2=r.accel_chip_mps2, gyro_chip_rads=r.gyro_chip_rads,
            accel_robot_mps2=r.accel_robot_mps2, accel_norm_mps2=accel_norm,
            accel_read_ms=r.accel_read_ms, gyro_read_ms=r.gyro_read_ms,
            accel_read_retries=r.accel_read_retries, gyro_read_retries=r.gyro_read_retries,
            dt_s=dt, mismatch_deg=mismatch_deg, plausible_deg=plausible_deg,
            consecutive_mismatches=self._consecutive_mismatches,
        )

        if mismatch_deg > plausible_deg:
            self._consecutive_mismatches += 1
            self.last_diagnostics.consecutive_mismatches = self._consecutive_mismatches
            if self._consecutive_mismatches >= SUSTAINED_MISMATCH_STEPS:
                fault = ImuTelemetryFault(
                    f"accelerometer vs. gyro mismatch ({mismatch_deg:.1f} deg vs. "
                    f"{plausible_deg:.1f} deg plausible) has persisted for "
                    f"{self._consecutive_mismatches} consecutive reads -- this is "
                    f"well past a normal shock/deceleration blip (see "
                    f"ImuTelemetryFault's docstring), treating as a broken sensor."
                )
                # See the module docstring's DIAGNOSTIC LOGGING section --
                # this is what lets a caller log the raw buildup, not just
                # the summary message, for the one read that never makes it
                # into a normal per-step CSV row.
                fault.diagnostics = self.last_diagnostics
                fault.mismatch_history = list(self._mismatch_history)
                raise fault
        else:
            self._consecutive_mismatches = 0
            self.last_diagnostics.consecutive_mismatches = 0

        blended = [
            (1.0 - ACCEL_CORRECTION_WEIGHT) * g + ACCEL_CORRECTION_WEIGHT * a
            for g, a in zip(gyro_predicted_dir, accel_gravity_dir)
        ]
        blended_norm = math.sqrt(sum(x * x for x in blended))
        self._filtered_gravity_dir = (
            [x / blended_norm for x in blended] if blended_norm > 1e-6 else gyro_predicted_dir
        )
        return list(self._filtered_gravity_dir), r.gyro_robot_rads
