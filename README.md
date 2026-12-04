# Single-Agent Vehicle Platooning

Train a follower to match a lead vehicle while holding a **1.5 s time headway**. The simulator uses **Gymnasium** for the control task and **Stable-Baselines3** for continuous-action DDPG. This is the single-follower precursor to the [multi-agent platooning study](https://github.com/KareemAghbari/Multi-Agent-Platooning).

![Lead and follower during the synthetic braking demonstration](media/car-following.gif)

## Control task

| Element | Design |
|---|---|
| Observation | Normalized follower speed, lead speed, bumper gap, and relative speed |
| Action | Longitudinal acceleration from -1.5 to 1.5 m/s² |
| Simulation | 0.1 s steps; the leader follows a prescribed speed profile |
| Reward | Shaped around a 1.5 s time gap, with penalties for unsafe spacing and acceleration effort |
| Termination | Stops when spacing crosses the minimum or maximum gap; reaching the end of the trajectory completes the trial |

## Synthetic benchmark

The public demo trains DDPG for **25,000 steps** on a generated 5 m/s slowdown, then evaluates it and a gap-and-relative-speed feedback controller on the same **40 scenarios**. Evaluation uses 20 reset seeds and two held-out slowdown magnitudes, 4 and 7 m/s. A completed trial reaches the end without a spacing-limit termination. Headway mean absolute error is measured after the first 10 seconds and averaged over completed trials. Both controllers start at headways of 1.3 to 1.9 s with follower speeds at 90 to 105% of the lead speed. This isolates the braking response from the catch-up task.

| Controller | Completed | Mean absolute headway error |
|---|---:|---:|
| Gap and relative-speed feedback | 40/40 | 0.034 s |
| DDPG | 40/40 | 0.073 s |

Both controllers completed all 40 scenarios. The feedback controller held the target headway more accurately in this test. In a separate baseline check using the original wider reset range, 20 of 40 trials terminated above the maximum gap before braking began.

![Trained DDPG policy during a held-out synthetic slowdown](media/ddpg-following.gif)

![Synthetic speed and time-headway response](media/car-following-response.png)

![Controller completion comparison](media/controller-comparison.png)

These results describe a short synthetic experiment. The original recorded-trajectory trainer is configured for 300,000 steps. The recorded dataset and original checkpoint stay local.

## Run

```powershell
python -m pip install -r requirements.txt
python demo.py
```

The demo generates its inputs in memory and saves outputs in `outputs/demo/`. For the original workflow, place an authorized trajectory file at `data/DataSet.txt` or set `PLATOON_DATASET` to its local path. Then run `python TrainingAgent3.py` followed by `python EvalScript3.py` with the saved checkpoint in the working directory.

| File | Purpose |
|---|---|
| `Follow1DEnv3.py` | Vehicle dynamics, observation, reward, and gap-limit handling |
| `TrainingAgent3.py` | Original DDPG training entry point |
| `EvalScript3.py` | Interactive viewer for the saved DDPG policy |
| `demo.py` | Synthetic training, matched benchmark, plots, and GIF |
| `media/` | Figures generated from synthetic inputs |
