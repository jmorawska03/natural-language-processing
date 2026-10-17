import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch

from plot_attention import (
    build_model,
    build_vocab,
    load_pairs,
    safe_filename,
    train_split_like_sklearn,
)


def normalize_word(word, grapheme_to_idx):
    missing = [char for char in word if char not in grapheme_to_idx]
    if not missing:
        return word
    fallback = word.lower()
    if fallback != word and all(char in grapheme_to_idx for char in fallback):
        print(f"Using lowercase fallback for {word}: {fallback}")
        return fallback
    print(f"Skipping {word}: characters not in grapheme vocabulary: {missing}")
    return None


def predict_attention(model, word, grapheme_to_idx, idx_to_phoneme, device, max_len):
    source = torch.tensor([grapheme_to_idx[char] for char in word], device=device)
    with torch.no_grad():
        predicted, attention = model.predict_with_attention(source, max_len=max_len)
    phonemes = [idx_to_phoneme[index] for index in predicted]
    if not phonemes:
        phonemes = ["<empty>"]
        attention = torch.zeros(1, len(word))
    return phonemes, attention.detach().cpu()


def plot_comparison(word, checkpoints, labels, grapheme_to_idx, phoneme_to_idx, idx_to_phoneme, output_dir, device, max_len):
    word = normalize_word(word, grapheme_to_idx)
    if word is None:
        return

    results = []
    for checkpoint, label in zip(checkpoints, labels):
        model = build_model(grapheme_to_idx, phoneme_to_idx, checkpoint, device)
        phonemes, attention = predict_attention(model, word, grapheme_to_idx, idx_to_phoneme, device, max_len)
        results.append((label, phonemes, attention))
        print(f"{word} / {label}: {' '.join(phonemes)}")

    max_rows = max(attention.size(0) for _, _, attention in results)
    fig_height = max(3.2, max_rows * 0.42 + 1.6)
    fig_width = max(12, len(results) * max(3.4, len(word) * 0.42))
    fig, axes = plt.subplots(1, len(results), figsize=(fig_width, fig_height), squeeze=False)
    axes = axes[0]

    for ax, (label, phonemes, attention) in zip(axes, results):
        image = ax.imshow(attention.numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(label)
        ax.set_xticks(range(len(word)))
        ax.set_xticklabels(list(word))
        ax.set_yticks(range(len(phonemes)))
        ax.set_yticklabels(phonemes)
        ax.set_xlabel("graphemes")
        ax.tick_params(axis="x", labelrotation=0)
    axes[0].set_ylabel("generated phonemes")

    fig.suptitle(f"Attention comparison for {word}")
    fig.colorbar(image, ax=axes, shrink=0.82, label="attention weight")
    output_path = output_dir / f"attention_comparison_{safe_filename(word)}.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/vm_ger-noacc.train.lex")
    parser.add_argument("--output-dir", default="plots")
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "runs/attention_1.pt",
            "runs/attention_2.pt",
            "runs/attention_3.pt",
            "runs/attention_4.pt",
        ],
    )
    parser.add_argument("words", nargs="*", default=["abschließend", "schließen", "einzuschließen", "Pfingstwochenende", "Datenschutz", "einsatzfähig"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    pairs = load_pairs(args.data)
    train_pairs = train_split_like_sklearn(pairs)
    grapheme_to_idx, phoneme_to_idx, idx_to_phoneme = build_vocab(train_pairs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoints = [Path(path) for path in args.checkpoints]
    labels = [path.stem.replace("attention_", "run ") for path in checkpoints]

    for word in args.words:
        plot_comparison(word, checkpoints, labels, grapheme_to_idx, phoneme_to_idx, idx_to_phoneme, output_dir, device, args.max_len)


if __name__ == "__main__":
    main()
