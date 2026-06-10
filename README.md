# FastTD3 + DICE

FastTD3 training with DICE-based density ratio estimation, optional Q Jacobian regularization, and monitoring utilities.

## Structure

```
├── train_dice_new.py          # Main training script
├── train_net.py               # Actor / Critic / DensityRatioNetwork definitions
├── train_ratio_params.py      # CLI arguments
├── fast_td3_utils.py          # ReplayBuffer, normalization, checkpoint helpers
├── dormant_neuron_tracker.py
├── plastictiy_tracker.py
└── environments/
    ├── humanoid_bench_env.py
    ├── isaaclab_env.py
    └── mujoco_playground_env.py
```

## Installation

```bash
conda create -n fast_td3_dice -y python=3.10
conda activate fast_td3_dice
pip install -r requirements.txt

# HumanoidBench
pip install --editable git+https://github.com/carlosferrazza/humanoid-bench.git#egg=humanoid-bench
```

## Usage

```bash
cd fast-td3-dice
python train_dice_new.py --env_name h1hand-run-v0 --exp_name FastTD3_DICE --seed 1
```

See `train_ratio_params.py` for all available arguments.

## License

MIT — see [LICENSE](LICENSE).
