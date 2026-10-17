import argparse
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch

from model import AttentionDecoder, AttentionEncoder, AttentionEncoderDecoder
from training import EMBEDDING_DIM, HIDDEN_SIZE

SOS = "<s>"
EOS = "</s>"


def load_pairs(filename):
    pairs = []
    with open(filename, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                word, phonemes = line.strip().split("	")
                pairs.append((list(word), phonemes.split()))
    return pairs


def train_split_like_sklearn(pairs, test_size=0.2, random_state=42):
    generator = torch.Generator().manual_seed(random_state)
    permutation = torch.randperm(len(pairs), generator=generator).tolist()
    test_count = math.ceil(len(pairs) * test_size)
    train_indices = permutation[test_count:]
    return [pairs[index] for index in train_indices]


def build_vocab(train_pairs):
    graphemes = sorted({grapheme for grapheme_seq, _ in train_pairs for grapheme in grapheme_seq})
    phonemes = sorted({phoneme for _, phoneme_seq in train_pairs for phoneme in phoneme_seq})
    phoneme_vocab = [SOS, EOS] + phonemes
    grapheme_to_idx = {token: index for index, token in enumerate(graphemes)}
    phoneme_to_idx = {token: index for index, token in enumerate(phoneme_vocab)}
    idx_to_phoneme = {index: token for token, index in phoneme_to_idx.items()}
    return grapheme_to_idx, phoneme_to_idx, idx_to_phoneme


def build_model(grapheme_to_idx, phoneme_to_idx, checkpoint, device):
    encoder = AttentionEncoder(len(grapheme_to_idx), EMBEDDING_DIM, HIDDEN_SIZE)
    decoder = AttentionDecoder(len(phoneme_to_idx), EMBEDDING_DIM, HIDDEN_SIZE)
    model = AttentionEncoderDecoder(
        encoder,
        decoder,
        phoneme_to_idx[SOS],
        phoneme_to_idx[EOS],
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def safe_filename(word):
    return "".join(char.lower() if char.isalnum() else "_" for char in word)


def plot_word(model, word, grapheme_to_idx, idx_to_phoneme, output_dir, device, max_len):
    missing = [char for char in word if char not in grapheme_to_idx]
    if missing:
        fallback = word.lower()
        if fallback != word and all(char in grapheme_to_idx for char in fallback):
            print(f"Using lowercase fallback for {word}: {fallback}")
            word = fallback
        else:
            print(f"Skipping {word}: characters not in grapheme vocabulary: {missing}")
            return

    source = torch.tensor([grapheme_to_idx[char] for char in word], device=device)
    with torch.no_grad():
        predicted, attention = model.predict_with_attention(source, max_len=max_len)

    phonemes = [idx_to_phoneme[index] for index in predicted]
    if not phonemes:
        phonemes = ["<empty>"]
        attention = torch.zeros(1, len(word))

    attention = attention.detach().cpu()
    output_path = output_dir / f"attention_{safe_filename(word)}.png"

    plt.figure(figsize=(max(6, len(word) * 0.75), max(3, len(phonemes) * 0.42)))
    plt.imshow(attention.numpy(), aspect="auto", cmap="viridis")
    plt.xticks(range(len(word)), list(word))
    plt.yticks(range(len(phonemes)), phonemes)
    plt.xlabel("Input graphemes")
    plt.ylabel("Generated phonemes")
    plt.title(f"Attention scores for {word}")
    plt.colorbar(label="Attention weight")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"{word}: {' '.join(phonemes)}")
    print(f"Wrote {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/attention_4.pt")
    parser.add_argument("--data", default="data/vm_ger-noacc.train.lex")
    parser.add_argument("--output-dir", default="plots")
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("words", nargs="*", default=["Dschungel", "Flugzeiten", "zuschicke"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    pairs = load_pairs(args.data)
    train_pairs = train_split_like_sklearn(pairs)
    grapheme_to_idx, phoneme_to_idx, idx_to_phoneme = build_vocab(train_pairs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(grapheme_to_idx, phoneme_to_idx, args.checkpoint, device)

    for word in args.words:
        plot_word(model, word, grapheme_to_idx, idx_to_phoneme, output_dir, device, args.max_len)


if __name__ == "__main__":
    main()
