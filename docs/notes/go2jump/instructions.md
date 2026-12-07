# Go2 jump: train and play

Run all commands from `BigRedGym/`.

## Train (MuJoCo GPU)

```bash
uv sync --frozen --extra gpu
uv run --frozen python start_from_scratch_train.py --iterations 1000
```

- **Inputs:** `start_from_scratch_train.py` (default experiment `V05`) and task settings in `gym/envs/go2/go2jump_config.py`.
- **Outputs:** `logs/go2jump_standing_reference/<run>/`, including `model_1000.pt`, saved configs, `branch_metadata.json` and `vitals.jsonl`.
- The timer observation caps at 5 seconds (`jump.timer_observation_cap`); raw timing is unchanged. Retrain to learn with this cap.

Optional CPU smoke test: `uv run --frozen python start_from_scratch_train.py --smoke`.

## Resume from 500 to 1000

```bash
uv run --frozen python start_from_scratch_train.py \
  --resume logs/go2jump_standing_reference/<run>/model_500.pt \
  --iterations 1000
```

**Input:** checkpoint plus its adjacent `branch_metadata.json` and matching training recipe. **Output:** a new run directory with `model_1000.pt`. The target is 1000 total updates, not 1000 additional updates. Model/optimizers resume; simulation/RNG state restarts.

## Play (MuJoCo CPU viewer)

Replace `<run>` with the training output folder name:

```bash
uv run --frozen python -m scripts.play \
  --task go2jump_standing_reference \
  --experiment_name go2jump_standing_reference \
  --original_cfg --load_run <run> --checkpoint 1000 \
  --backend mujoco --device cpu --seed 17
```

**Inputs:** `logs/go2jump_standing_reference/<run>/model_1000.pt` and saved source configs in that run. **Output:** an interactive viewer (no video file by default). Saved source configs do not automatically apply all effective launcher overrides from metadata.

**Keys:** F8/F9 adjust height, F12 arms/rearms, F10 triggers. Click/focus the viewer first.

## VSim (licensed setup required; native execution unverified)

Train with:

```bash
uv run --frozen --extra vsim --env-file .env.vsim python start_from_scratch_train.py --backend vsim --iterations 1000
```

For playback, use the same `scripts.play` arguments above, but prefix Python with `uv run --frozen --extra vsim --env-file .env.vsim` and select `--backend vsim --device cuda:0`. Keys: J/L height, R arm/rearm, I trigger. Inputs/outputs follow the same paths; `.env.vsim` supplies the VSim environment setup.
