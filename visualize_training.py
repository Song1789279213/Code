import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

COLORS = {
    "blue": "#A3BEFA",
    "blue_dark": "#2E4780",
    "gold": "#FFE15B",
    "gold_dark": "#736422",
    "olive": "#A3D576",
    "olive_dark": "#386411",
}


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
            "font.monospace": ["Consolas", "DejaVu Sans Mono", "monospace"],
        },
    )


def add_chart_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.08, 0.965, title, ha="left", va="top", fontsize=15, fontweight="semibold", color=TOKENS["ink"])
    fig.text(0.08, 0.925, subtitle, ha="left", va="top", fontsize=9, color=TOKENS["muted"])


def load_jsonl(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Training history not found: {path}")

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc

    if not rows:
        raise ValueError(f"Training history is empty: {path}")
    return rows


def load_summary(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def metric(rows: list[dict[str, float]], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


def write_text_summary(rows: list[dict[str, float]], summary: dict[str, object], output_path: Path) -> None:
    first = rows[0]
    last = rows[-1]
    best = min(rows, key=lambda row: float(row["eval_loss"]))
    loss_drop = float(first["eval_loss"]) - float(last["eval_loss"])
    accuracy_gain = float(last["token_accuracy"]) - float(first["token_accuracy"])

    lines = [
        "Transformer training analysis",
        "",
        f"steps_recorded: {len(rows)}",
        f"first_step: {int(first['step'])}",
        f"last_step: {int(last['step'])}",
        f"eval_loss_start: {float(first['eval_loss']):.4f}",
        f"eval_loss_end: {float(last['eval_loss']):.4f}",
        f"eval_loss_drop: {loss_drop:.4f}",
        f"best_step: {int(best['step'])}",
        f"best_eval_loss: {float(best['eval_loss']):.4f}",
        f"final_perplexity: {float(last['perplexity']):.4f}",
        f"token_accuracy_start: {float(first['token_accuracy']):.4f}",
        f"token_accuracy_end: {float(last['token_accuracy']):.4f}",
        f"token_accuracy_gain: {accuracy_gain:.4f}",
    ]
    if summary:
        lines.extend(
            [
                f"device: {summary.get('device', 'unknown')}",
                f"torch_version: {summary.get('torch_version', 'unknown')}",
                f"parameter_count: {summary.get('parameter_count', 'unknown')}",
                f"checkpoint: {summary.get('checkpoint', 'unknown')}",
                f"generated: {summary.get('generated', 'unknown')}",
            ]
        )
        qkv_weight_norms = summary.get("qkv_weight_norms", [])
        if qkv_weight_norms:
            lines.extend(["", "qkv_weight_norms:"])
            for row in qkv_weight_norms:
                lines.append(
                    "  "
                    f"layer {row['layer']}: "
                    f"q={float(row['q_proj']):.4f}, "
                    f"k={float(row['k_proj']):.4f}, "
                    f"v={float(row['v_proj']):.4f}, "
                    f"out={float(row['out_proj']):.4f}"
                )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_training(
    rows: list[dict[str, float]],
    summary: dict[str, object],
    png_path: Path,
    svg_path: Path,
) -> None:
    use_chart_theme()
    steps = metric(rows, "step")
    final = rows[-1]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.09, hspace=0.34)
    add_chart_header(
        fig,
        "Transformer training metrics",
        "Evaluation snapshots from checkpoints/training_history.jsonl; lower loss and perplexity are better, higher token accuracy is better.",
    )

    sns.lineplot(x=steps, y=metric(rows, "train_loss"), ax=axes[0], color=COLORS["gold"], linewidth=1.2, label="Train loss")
    sns.lineplot(x=steps, y=metric(rows, "eval_loss"), ax=axes[0], color=COLORS["blue"], linewidth=1.2, label="Eval loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="upper right", frameon=False, ncol=2)

    sns.lineplot(x=steps, y=metric(rows, "perplexity"), ax=axes[1], color=COLORS["blue_dark"], linewidth=1.2)
    axes[1].set_ylabel("Perplexity")

    sns.lineplot(x=steps, y=metric(rows, "token_accuracy"), ax=axes[2], color=COLORS["olive"], linewidth=1.2)
    axes[2].set_ylabel("Token accuracy")
    axes[2].set_xlabel("Training step")
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    for ax in axes:
        ax.tick_params(colors=TOKENS["muted"], labelsize=8)
        ax.xaxis.label.set_color(TOKENS["ink"])
        ax.yaxis.label.set_color(TOKENS["ink"])
        ax.spines["left"].set_color(TOKENS["axis"])
        ax.spines["bottom"].set_color(TOKENS["axis"])

    note = (
        f"Final eval loss {float(final['eval_loss']):.3f}, "
        f"perplexity {float(final['perplexity']):.3f}, "
        f"accuracy {float(final['token_accuracy']):.1%}."
    )
    generated = summary.get("generated")
    if generated:
        note += f" Generated sample: {generated}"
    fig.text(0.08, 0.03, note, ha="left", va="bottom", fontsize=8, color=TOKENS["muted"])

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)


def plot_qkv_relations(summary: dict[str, object], png_path: Path, svg_path: Path) -> bool:
    matrices = summary.get("qkv_relation_matrices", [])
    if not matrices:
        return False

    use_chart_theme()
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 4.2), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.76, bottom=0.16, wspace=0.32)
    add_chart_header(
        fig,
        "Learned QKV relation matrices",
        "Rows are transformed Q, K, V outputs; columns are source Q, K, V projections. Identity means standard attention.",
    )

    labels = ["Q", "K", "V"]
    for ax, item in zip(axes[0], matrices):
        matrix = item["matrix"]
        sns.heatmap(
            matrix,
            ax=ax,
            cmap=sns.diverging_palette(25, 220, as_cmap=True),
            center=0,
            annot=True,
            fmt=".3f",
            square=True,
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=1,
            linecolor=TOKENS["panel"],
        )
        ax.set_title(f"Layer {item['layer']}", fontsize=10, color=TOKENS["ink"])
        ax.set_xlabel("Source projection")
        ax.set_ylabel("Mixed projection")
        ax.tick_params(axis="both", colors=TOKENS["muted"], labelsize=8)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize metrics produced by train_transformer.py.")
    parser.add_argument("--history", type=Path, default=Path("checkpoints/training_history.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("checkpoints/run_summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.history)
    summary = load_summary(args.summary)
    chart_path = args.output_dir / "training_metrics.png"
    svg_path = args.output_dir / "training_metrics.svg"
    qkv_chart_path = args.output_dir / "qkv_relation_matrices.png"
    qkv_svg_path = args.output_dir / "qkv_relation_matrices.svg"
    summary_path = args.output_dir / "training_summary.txt"
    plot_training(rows, summary, chart_path, svg_path)
    wrote_qkv = plot_qkv_relations(summary, qkv_chart_path, qkv_svg_path)
    write_text_summary(rows, summary, summary_path)
    print(f"chart={chart_path}")
    print(f"svg={svg_path}")
    if wrote_qkv:
        print(f"qkv_chart={qkv_chart_path}")
        print(f"qkv_svg={qkv_svg_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
