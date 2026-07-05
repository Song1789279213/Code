import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TrainConfig:
    vocab_size: int = 32
    seq_len: int = 32
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    batch_size: int = 64
    train_steps: int = 200
    eval_every: int = 50
    eval_batches: int = 20
    lr: float = 3e-4
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    history_path: str = "checkpoints/training_history.jsonl"
    summary_path: str = "checkpoints/run_summary.json"


class QKVRelationSelfAttention(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.qkv_relation = nn.Parameter(torch.eye(3))
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        q = self._split_heads(self.q_proj(x), batch_size, seq_len)
        k = self._split_heads(self.k_proj(x), batch_size, seq_len)
        v = self._split_heads(self.v_proj(x), batch_size, seq_len)

        qkv = torch.stack((q, k, v), dim=2)
        q, k, v = torch.einsum("ij,bhjtd->bhitd", self.qkv_relation, qkv).unbind(dim=2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))

    def _split_heads(self, x: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        return x.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = QKVRelationSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model * 4, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyCausalTransformer(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.seq_len, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tokens.shape
        if seq_len > self.config.seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max {self.config.seq_len}")

        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)

    def qkv_relation_matrices(self) -> list[dict[str, object]]:
        return [
            {
                "layer": layer_idx,
                "matrix": block.attn.qkv_relation.detach().cpu().tolist(),
            }
            for layer_idx, block in enumerate(self.blocks)
        ]

    def qkv_weight_norms(self) -> list[dict[str, float]]:
        rows = []
        for layer_idx, block in enumerate(self.blocks):
            rows.append(
                {
                    "layer": layer_idx,
                    "q_proj": block.attn.q_proj.weight.detach().norm().item(),
                    "k_proj": block.attn.k_proj.weight.detach().norm().item(),
                    "v_proj": block.attn.v_proj.weight.detach().norm().item(),
                    "out_proj": block.attn.out_proj.weight.detach().norm().item(),
                }
            )
        return rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_batch(config: TrainConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, config.vocab_size, (config.batch_size, 1), device=device)
    steps = torch.randint(1, 4, (config.batch_size, 1), device=device)
    offsets = torch.arange(config.seq_len + 1, device=device).unsqueeze(0)
    sequences = (starts + steps * offsets) % config.vocab_size
    return sequences[:, :-1].long(), sequences[:, 1:].long()


@torch.no_grad()
def evaluate(model: nn.Module, config: TrainConfig, device: torch.device) -> dict[str, float]:
    model.eval()
    losses = []
    correct = 0
    total = 0
    for _ in range(config.eval_batches):
        inputs, targets = make_batch(config, device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.reshape(-1))
        losses.append(loss.item())
        predictions = logits.argmax(dim=-1)
        correct += (predictions == targets).sum().item()
        total += targets.numel()
    model.train()
    mean_loss = sum(losses) / len(losses)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "token_accuracy": correct / total,
    }


@torch.no_grad()
def generate(model: nn.Module, prompt: list[int], max_new_tokens: int, device: torch.device) -> list[int]:
    model.eval()
    tokens = torch.tensor([prompt], dtype=torch.long, device=device)
    max_len = model.config.seq_len
    for _ in range(max_new_tokens):
        context = tokens[:, -max_len:]
        logits = model(context)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens.squeeze(0).tolist()


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    step: int,
    metrics: dict[str, float],
) -> Path:
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "tiny_transformer.pt"
    torch.save(
        {
            "step": step,
            "config": asdict(config),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )
    return path


def append_jsonl(path: Path, record: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def load_for_inference(path: Path, device: torch.device) -> TinyCausalTransformer:
    payload = torch.load(path, map_location=device, weights_only=False)
    config = TrainConfig(**payload["config"])
    model = TinyCausalTransformer(config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model


def train(config: TrainConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyCausalTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    parameter_count = sum(p.numel() for p in model.parameters())
    history_path = Path(config.history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text("", encoding="utf-8")
    summary_path = Path(config.summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"device={device}")
    print(f"torch={torch.__version__}")
    print(f"parameters={parameter_count:,}")

    best_metrics = {"loss": float("inf"), "perplexity": float("inf"), "token_accuracy": 0.0}
    checkpoint_path = Path(config.checkpoint_dir) / "tiny_transformer.pt"
    for step in range(1, config.train_steps + 1):
        inputs, targets = make_batch(config, device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % config.eval_every == 0 or step == config.train_steps:
            metrics = evaluate(model, config, device)
            record = {
                "step": step,
                "train_loss": loss.item(),
                "eval_loss": metrics["loss"],
                "perplexity": metrics["perplexity"],
                "token_accuracy": metrics["token_accuracy"],
            }
            print(json.dumps({key: round(value, 4) for key, value in record.items()}, ensure_ascii=True))
            is_best = metrics["loss"] <= best_metrics["loss"]
            append_jsonl(history_path, {**record, "is_best": is_best})
            if is_best:
                best_metrics = metrics
                checkpoint_path = save_checkpoint(model, optimizer, config, step, metrics)

    reloaded = load_for_inference(checkpoint_path, device)
    prompt = [3, 5, 7, 9]
    generated = generate(reloaded, prompt=prompt, max_new_tokens=8, device=device)
    summary_path.write_text(
        json.dumps(
            {
                "architecture": "custom_qkv_relation_transformer",
                "device": str(device),
                "torch_version": torch.__version__,
                "parameter_count": parameter_count,
                "checkpoint": str(checkpoint_path),
                "history_path": str(history_path),
                "config": asdict(config),
                "best_metrics": best_metrics,
                "qkv_relation_matrices": reloaded.qkv_relation_matrices(),
                "qkv_weight_norms": reloaded.qkv_weight_norms(),
                "prompt": prompt,
                "generated": generated,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"checkpoint={checkpoint_path}")
    print(f"history={history_path}")
    print(f"summary={summary_path}")
    print(f"prompt={prompt}")
    print(f"generated={generated}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a tiny causal Transformer end to end.")
    for field_name, field_value in asdict(TrainConfig()).items():
        arg_type = type(field_value)
        parser.add_argument(f"--{field_name.replace('_', '-')}", type=arg_type, default=field_value)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
