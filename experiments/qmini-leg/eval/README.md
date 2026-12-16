# Policy evaluation, hardware log analysis, mock deploy

The scripts used from 2026-10-12 to 2026-10-25 to compare walking policies, check
them before a hardware test, and analyse the hardware runs. They lived in a
session scratchpad and were rebuilt on 2026-11-30 from the conversation record
(creation plus every later patch, replayed in order). Verified against outputs
recorded at the time: the hardware scripts reproduce them exactly; `fall_test`
and `lift_asym` (fixed seeds) exactly; `sim_lat_probe` within run-to-run noise.
`walk_eval`, `sim_cmd_stats`, `soft_stop_sim` had no seed, so their old outputs
varied from run to run; they now take `SEED` (default 7) and repeat exactly.

Paths below are from `experiments/qmini-leg`. `I` = `.../IsaacLab/isaaclab.sh`,
`P` = a bundle's `policy.pt`, `LIB` = the gait library the policy was trained on
(e.g. `gait_library_1p5x_v7.npz` in the task folder).

## Before a hardware test (sim, Isaac)

| script | what | run |
|---|---|---|
| `fall_test.py` | falls per env-minute under training conditions (randomization + command sampling) | `$I -p eval/fall_test.py --policy $P --task <task> --seconds 60 --envs 256 --headless` |
| `lift_asym.py` | L/R whole-foot lift (lowest heel/toe point), share of one-sided envs | `... --policy $P --task <task> [--zero-cmd] --headless` |
| `walk_eval.py` | achieved speed / drift / falls per fixed command, residual and foot-flat stats | `TASK=<task> $I -p eval/walk_eval.py --policy $P --library $LIB --range-scale 0.75 --start-phase 0.0 --headless` (also 0.5) |
| `sim_cmd_stats.py` | per command: pitch/roll, yaw rate, rate-limit clamps (sim side of `hw_walk_analysis`) | `TASK=<task> ... --policy $P --library $LIB --headless` |
| `soft_stop_sim.py` | soft stop at each phase: falls during the ramp/hold -> pick `--soft-stop-phases` | `PER=24 ... --policy $P --task <task> --friction 0.3 --phases 0.30,0.35,0.80,0.85 --headless` (phase x 2.2 s = deploy seconds) |
| `cmd_terms.py` | mean of every reward/log term at one command (`--friction`, default 0.3) | `TASK=<task> ... --policy $P --library $LIB --cmd=0.175,0,0 --out terms.json --headless` |
| `sim_lat_probe.py` | lateral signature (roll rms, roll spectrum, weight shift at phase 0.10/0.60, per-cycle lift, asym, yaw, per-joint response gain); sim overrides `--k --zeta --kp --kd --kp-joint yaw=..,roll=.. --delay` for sim fitting | `... --policy $P --task <task> --tag name [--cmd=...] --headless` |
| `sim_imu_walk.py` | walking with the robot IMU's complementary filter modelled: true vs filtered roll, accelerometer-only roll, lateral/forward specific force per command, vs a robot log's raw IMU columns (`--filter 0` = policy sees true gravity) | `TASK=<task> $I -p eval/sim_imu_walk.py --policy $P [--hw control_loop_X.csv] --headless` |

Diagnostics used once or twice: `sim_phase_profile.py`, `sim_com_test.py` (base CoM
shift), `strafe_probe.py`, `swing_debug.py`, `heel_toe_check.py`.

Then export the bundle (`../export_policy_for_deployment.py ... --residual-actions
--gait-library $LIB --command-range-scale 0.75`) and mock-deploy it (below).

## After a hardware test (plain python, robot_deploy control_loop CSVs)

| script | what |
|---|---|
| `hw_walk_analysis.py CSV...` | per command segment: pitch/roll, yaw rate vs command, residuals, rate clamps, tracking error |
| `hw_signature.py CSV...` | per command group, same definitions as `sim_lat_probe` (compare sim vs robot directly) |
| `hw_lift_cycles.py CSV...` | per gait cycle FK foot lift L/R by command type |
| `hw_lift_vs_lean.py CSV...` | lean vs L-R lift per zero-command cycle (the "loaded foot can't lift" check) |
| `hw_phase_profile.py CSV [zero/back/fwd]` | phase-binned foot heights, knee target/actual, clamps, roll |
| `hw_pop_cycles.py CSV` | per zero-command cycle: swing lift, the other foot's pop after landing (double step), roll at 4 phases |
| `hw_foot_tilt.py CSV` | phase-binned sideways tilt of each foot in the world (stance foot on its edge = rocking gait); `sim_foot_tilt.py --policy P --task T --headless` is the sim side (also checks the FK against the true foot orientation) |
| `hw_joint_gain.py CSV...` | per-joint response gain (the number the stage-12 sim fit used) |
| `sim_replay_targets.py` | plays a hardware CSV's joint targets open-loop in sim and compares body roll/pitch per phase plus sim foot lift: does the sim body respond to the SAME leg motion like the robot? (fit contact stiffness etc.) | `$I -p eval/sim_replay_targets.py --csv CSV --task <task> --pitch-hold 100 --pitch-sign -1 [--k 40000] [--t1 37] --headless`; without `--pitch-hold` the open-loop sim tips over backward. `[FIT]` line = roll profile error/corr + the sim's double-step pops. Sweep knobs: `--friction`, `--k --zeta`, `--kp-scale roll=0.5`, `--joint-friction`, `--joint-viscous`, `--add-mass 1.1 --add-at 0,0,0.15`; extra tables: `--joint-err` (actual-target per joint, hw vs sim), `--slip` (sideways foot sliding while down) ; `--library LIB.npz [--cmd 0,0,0 --seconds 20]` plays a gait library's reference instead of a CSV (no policy: can the animation alone lift a foot? `[LIBSUM]` line), `--usd X.usda --foot-inward-cm D` for a modified robot model |
| `real_gait.py CSV` | FK lift summary; also the FK library the `hw_*` scripts load |
| `lift_windows.py` | FK lift in time windows of one run |

## Mock deploy (no robot)

Fake motors, IMU, gamepad (FIFO) and terminal around the real `robot_deploy.py`.
A zero policy (`ZERO=1`) must reproduce the gait reference exactly.

    BUNDLE=deploy_bundle_... ZERO=1 python3 eval/mock_deploy/mock_walk_nokf.py $PWD robot_config_qmini_walk.json
    # expect: RESIDUAL zero-policy ... = 0.000 deg, CSV columns ok: True
    BUNDLE=... ZERO=1 python3 eval/mock_deploy/mock_walk_resume.py $PWD robot_config_qmini_walk.json   # sticks, B stop, A resume

The stand reference only exists on the robot, so the mock writes a config copy
with a fake one to `$MOCK_DIR` (default: a new temp dir), with the logs.
`mock_calib.py` tests the absolute calibration itself (`record` / `run` modes).

The per-joint gain test lives one level up: `joint_gain_test.py`,
`joint_gain_test_sim.py`, `analyze_joint_gain_test.py`.
