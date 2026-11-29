# Drone swarm simulation

A 3D drone swarm simulation in Python, with a viewer for AirSim (AirSimNH).

## Correction to the earlier findings

The file *Drone Swarm Defense — Findings Summary (Plain Language).pdf* says the
reinforcement-learning (RL) agent matched the rule-based methods without being
told any rules. **That claim is not supported.**

In the earlier code, an invalid choice by the agent was silently replaced by the
Threat rule, which ended up making most of the choices. In a check on 200
identical setups, the rule made 88% of the shots, and the agent's score
(54.62% ± 0.48) was not meaningfully different from random actions
(54.12% ± 0.50).

The fallback has since been removed. Current results, on 1,000 identical setups
(95% confidence intervals), are in `results/evaluation.csv`:

| Method | Interception rate |
|---|---|
| Closest rule | 54.94% ± 0.21 |
| Threat rule | 54.94% ± 0.21 |
| RL, five training runs | 53.94% to 54.03% |
| Fastest rule | 53.12% ± 0.19 |
| Predicted rule | 52.91% ± 0.20 |
| Random | 52.72% ± 0.19 |

The current agent does better than random but worse than the Closest and Threat
rules. Do not compare these figures with those in the PDF.

## Setup

Python 3.10, in PowerShell from the project folder.

```powershell
py -3.10 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run without AirSim

| Command | Purpose |
|---|---|
| `python main.py` | 2D plot of one run |
| `python test_env.py` | quick check without graphics |
| `python train_rl.py` | train an agent, saved in `models/masked/seed0` |
| `python evaluate_rl.py` | compare methods |

Run these with `.\.venv\Scripts\python.exe`.

## Run in AirSim

The AirSim client is old and installs best in its own environment. It needs the
packages above, so install those into it too.

```powershell
py -3.10 -m venv .venv-airsim
```

```powershell
.\.venv-airsim\Scripts\python.exe -m pip install -r requirements.txt msgpack-rpc-python==0.4.1
```

```powershell
.\.venv-airsim\Scripts\python.exe -m pip install --no-build-isolation -r requirements-airsim.txt
```

Start the simulator (adjust the path to where AirSimNH is unpacked):

```powershell
& "$HOME\Downloads\AirSimNH\AirSimNH\WindowsNoEditor\AirSimNH.exe" -settings="$PWD\airsim_settings.json" -windowed -ResX=1280 -ResY=720
```

Play one run:

```powershell
.\.venv-airsim\Scripts\python.exe airsim_bridge.py --policy rl
```

AirSim only displays the Python simulation; it does not fly the drones. Each run
is saved under `recordings/` unless you pass `--no-record`.

## Outdated files

These belong to the earlier agent and do not work with the current code:

- `ppo_drone_swarm.zip`
- `models/best_model.zip`
- `vecnormalize.pkl`
- `logs/evaluations.npz`
- `diagnose_rl.py`
- `diagnose_rl2.py`
