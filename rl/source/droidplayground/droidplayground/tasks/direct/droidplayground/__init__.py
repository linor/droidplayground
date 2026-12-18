# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="DroidPlayground-QMini-Leg",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiLegEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniLegPPORunnerCfg",
    },
)

# Omnidirectional walking from the stylized_gait reference library (same env
# class, QminiWalkEnvCfg sets gait_library_path; observation 31 = step-in-place
# 28 + the command vx, vy, wz).
gym.register(
    id="DroidPlayground-QMini-Walk",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkPPORunnerCfg",
    },
)

# Walking stage 2: resume from a stage-1 run with the four late penalties back
# on and the exploration std capped at 0.5 (see QminiWalkStage2EnvCfg).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage2",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 5: gait library v7 (lateral pelvis sway) at the 2x cadence
# (from stage 3) and at the 1.5x cadence (from stage 4).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage5",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)
gym.register(
    id="DroidPlayground-QMini-Walk-Stage5-Cadence15",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage5Cadence15EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 9: stage 8 with the knee swing target anchored at mid stance.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage9",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage9EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

gym.register(
    id="DroidPlayground-QMini-Walk-Stage10",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage10EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

gym.register(
    id="DroidPlayground-QMini-Walk-Stage11",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage11EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

gym.register(
    id="DroidPlayground-QMini-Walk-Stage12",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage12EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

gym.register(
    id="DroidPlayground-QMini-Walk-Stage13",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage13EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

gym.register(
    id="DroidPlayground-QMini-Walk-Stage14",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage14EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 15: stage 14 with foot contact stiffness fitted to the robot (k 40000).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage15",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage15EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 16: stage 15 with higher floor friction in training and a planted-foot lift penalty (no double step).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage16",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage16EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 17: gait library v8 (authored 1x cadence, level body, 5 cm sway) + body angular-rate penalty.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage17",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage17EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 18: stage 17 with the stance-foot tilt measured against the reference's own tilt (follow the sway); LR cap 3e-4.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage18",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage18EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 19: stage 18 with the joint target rate limit raised 10 -> 15 deg per step.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage19",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage19EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 20: stage 18 (rate limit 10) with the residual step-limit penalty starting at 2 deg per step (smooth push-off).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage20",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage20EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 21: stage 20 with the step-limit penalty weighted x4 on knee and ankle.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage21",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage21EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 22: stage 21 with the knee/ankle step-limit weight halved (4 -> 2).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage22",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage22EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 23: stage 22 with the body-pitch margin 3 -> 1.5 deg.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage23",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage23EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 24: stage 23 observing gravity through the robot's IMU filter.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage24",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage24EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 25: stage 24 on a lower friction range + yaw-wobble penalty.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage25",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage25EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage18PPORunnerCfg",
    },
)

# Walking stage 8: stage 7 with foot heights from the ground (no stance capture).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage8",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage8EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 7: stage 6 + a left/right swing symmetry penalty.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage7",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage7EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 6: stage 5 (1.5x, v7) + the deploy's rate limit, a roll-bias
# penalty and more left/right asymmetry in the randomization.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage6",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 4: stage 3 at the 1.5x cadence (less body roll), same commands.
gym.register(
    id="DroidPlayground-QMini-Walk-Stage4",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)

# Walking stage 3: the full command range, resumed from stage 2 (same runner).
gym.register(
    id="DroidPlayground-QMini-Walk-Stage3",
    entry_point=f"{__name__}.qmini_leg_env:QminiLegEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_leg_env:QminiWalkStage3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_qmini_leg_ppo_cfg:QMiniWalkStage2PPORunnerCfg",
    },
)
