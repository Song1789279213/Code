# Isolated Transformer Training Environment

This folder contains a minimal, isolated PyTorch Transformer training flow.

## Environment

The environment is local to this project:

```powershell
.\.venv-transformer\Scripts\python.exe --version
.\.venv-transformer\Scripts\python.exe -m pip list
```

It does not use the system Python packages. The current machine has Python 3.14
as the global default, so this project uses a separate Python 3.13 virtual
environment for compatibility with PyTorch.

## Install

```powershell
py -3.13 -m venv .venv-transformer
.\.venv-transformer\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-transformer\Scripts\python.exe -m pip install -r requirements-transformer.txt
```

## Run Training

```powershell
.\.venv-transformer\Scripts\python.exe .\train_transformer.py
```

The script trains a tiny causal Transformer on synthetic sequence data, evaluates
it during training, saves `checkpoints\tiny_transformer.pt`, reloads the
checkpoint, and runs a short generation example.

The model uses a custom attention block instead of `nn.TransformerEncoderLayer`.
Each block exposes independent `q_proj`, `k_proj`, `v_proj`, and `out_proj`
weights. Before attention is computed, Q, K, and V are mixed by a learnable
`3 x 3` `qkv_relation` matrix initialized as identity:

```text
[Q']   [r_qq r_qk r_qv] [Q]
[K'] = [r_kq r_kk r_kv] [K]
[V']   [r_vq r_vk r_vv] [V]
```

This starts as standard Transformer attention and lets training learn parameter
relationships between Q, K, and V.

It also writes:

- `checkpoints\training_history.jsonl`: evaluation snapshots for analysis
- `checkpoints\run_summary.json`: run metadata, final checkpoint, generation sample, QKV relation matrices, and Q/K/V weight norms

## Visualize Training

```powershell
.\.venv-transformer\Scripts\python.exe .\visualize_training.py
```

The visualization script reads the generated training files and writes:

- `reports\training_metrics.png`
- `reports\training_metrics.svg`
- `reports\qkv_relation_matrices.png`
- `reports\qkv_relation_matrices.svg`
- `reports\training_summary.txt`

## Notes

`nvidia-smi` reports an NVIDIA driver with CUDA 11.4 support. Modern PyTorch CUDA
wheels usually require newer drivers, so this setup intentionally uses the CPU
wheel to avoid CUDA package conflicts. The training script still detects CUDA
automatically if a compatible GPU PyTorch build is installed later in another
isolated environment.
