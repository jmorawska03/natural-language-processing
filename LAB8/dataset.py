from sklearn.model_selection import train_test_split
import torch
SOS = "<s>"
EOS = "</s>"


def load_data(filename):
    """
        Load data from a tab-separated text file into pairs of characters and pronunciation tokens.
        Parse each line to split the raw words into grapheme lists and phoneme sequences.
        """
    pairs = []
    with open(filename) as f:
        for line in f:
            if line.strip():
                word, phonemes = line.strip().split("\t")
                pairs.append((list(word), phonemes.split()))
    return pairs


def build_vocab(pairs):
    """
        Construct the character and phoneme vocabularies based on the training sequence pairs.
        Append sequence tracking boundary tags and generates mapping dictionaries.
        """
    graphemes = sorted({g for g_seq, _ in pairs for g in g_seq})
    phonemes = sorted({p for _, p_seq in pairs for p in p_seq})
    g_vocabulary = graphemes
    p_vocabulary = [SOS, EOS] + phonemes
    grapheme_to_idx = {t: idx for idx, t in enumerate(g_vocabulary)}
    phoneme_to_idx = {t: idx for idx, t in enumerate(p_vocabulary)}
    idx_to_phoneme = {idx: t for t, idx in phoneme_to_idx.items()}
    return grapheme_to_idx, phoneme_to_idx, idx_to_phoneme


def prepare_datasets(data_path, test_size=0.2, random_state=42):
    """
        Split the dataset into training and testing subsets and convert them into tensor representations.
        """
    pairs = load_data(data_path)
    train_pairs, test_pairs = train_test_split(pairs, test_size=test_size, random_state=random_state)
    grapheme_to_idx, phoneme_to_idx, idx_to_phoneme = build_vocab(train_pairs)

    train_data = [(
            torch.tensor([grapheme_to_idx[g] for g in g_seq]),
            torch.tensor([phoneme_to_idx[SOS]] + [phoneme_to_idx[p] for p in p_seq] + [phoneme_to_idx[EOS]]))
        for g_seq, p_seq in train_pairs]
    test_data = [(
            torch.tensor([grapheme_to_idx[g] for g in g_seq]),
            torch.tensor([phoneme_to_idx[SOS]] + [phoneme_to_idx[p] for p in p_seq] + [phoneme_to_idx[EOS]]))
        for g_seq, p_seq in test_pairs]

    return train_data, test_data, grapheme_to_idx, phoneme_to_idx, idx_to_phoneme
