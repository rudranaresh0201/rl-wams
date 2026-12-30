# Can RL steer a world-action model's noise to get better actions?

A small replication of [LoRN (Wei Liu, Abrar Anwar, Huihua Zhao, Soha Pouya, Yan Chang, 2026)](https://arxiv.org/abs/2611.23628) on one task, run on free Kaggle GPUs.

The robot is driven by `lerobot/Cosmos3-Edge-Policy-LIBERO`, a 4.6B world-action model. It is a flow-matching model: it starts from noise and turns it in 8 steps into a short imagined video plus the robot's moves. Here the whole model stays frozen, the action part too. A 1M-parameter SAC network looks at the camera view and the joints and outputs 32 numbers, which steer the 38,400 values of the *video* noise it starts from. The action noise stays random.

![Where RL plugs into the model](diagram.png)

Task: LIBERO-90, task 13, "put the black bowl at the front on the plate". The only reward is success.

## Result

100 new tables (seeds 900 to 999), none used in training, the same tables for every player:

| Starting noise | Solved | Right bowl lifted first |
|---|---|---|
| **picked by RL** | **73** | 68 |
| RL, blindfolded (its average pick, no camera) | 57 | 68 |
| best of 6 fixed noises | 46 | 43 |
| random (how the model normally runs) | 34 | 29 |

Paired on the same tables, two-sided sign test:

| RL against | only RL solved | only the other solved | p |
|---|---|---|---|
| random noise | 44 | 5 | < 0.0001 |
| best fixed noise | 38 | 11 | 0.0001 |
| blindfolded copy | 26 | 10 | 0.011 |

`RUN=results/exam1:results/exam2 python3 report.py` prints these numbers from the raw results.

## What this does and does not show

- RL-picked noise clearly beats random noise on this task. This was the second training from scratch; the first one also won, 61 against 33 on 100 other tables.
- In this training the network gains from seeing the table (73 against 57). In the first training it did not (61 against 61). So this is not settled.
- RL and its blindfolded copy lift the right bowl first equally often. The extra wins come later in the try.
- One task, one simulator, no real robot.
- Tables 900 to 949 were run twice. The first session ended before its files were saved; only its printed scores survived, for 47 to 48 tables per player (RL 38/48, blindfolded 32/48, fixed 21/47, random 17/47). Before the second run it was decided that the complete second run is the one that counts.

## Training

473 tries in three sessions of about 1 hour on two T4 GPUs, 19,914 updates. The settings follow the paper's table for Cosmos3-Edge where the hardware allowed it; the warm-up is shorter because only 4 simulators fit.

## Files

- `steer/` the steering formula (`my_noise.py`), the RL part (`rl_core.py`, `learn.py`), the robots (`play.py`), the model wrapper (`wam_test.py`)
- `notebooks/` the five Kaggle notebooks: three for training, two for the exam. They expect private Kaggle inputs, so they show how it was run and do not start as they are.
- `results/` every exam try, one line each
- `actor.pt` the trained network
- `video/` the code that draws the diagram and the clips from the recorded tries. The simulator scene and the recordings are not included, they are too large.

## Credits

The method is from the LoRN paper. The model is NVIDIA's Cosmos3-Edge in the LeRobot version, the simulator is LIBERO. The code was written with Claude Code (Anthropic).
