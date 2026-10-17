import sys
import torch
import numpy as np
from sklearn.model_selection import train_test_split


def load_text(path):
    """
        Load a text file, convert all characters to lowercase, and split into a list of characters.
        """
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().lower()
    except FileNotFoundError:
        print(f"Error: File '{path}' not found.", file=sys.stderr)
        sys.exit(1)
    return list(text)


def build_vocabulary(text):
    """
        Create an alphabetically sorted list of unique letters and a mapping dictionary.
        Each letter from the text is assigned an integer index.
        """
    vocabulary = sorted(set(text))
    letter_index = {letter: index for index, letter in enumerate(vocabulary)}
    return letter_index, vocabulary


def create_dataset(text, letter_index, ngram_order):
    """
        Generate training and testing dataset using a context window.
        Splits the text into input histories and target characters to predict.
        """
    X = []
    Y = []
    examples = []

    for i in range(len(text) - ngram_order + 1):
        previous = text[i: i + ngram_order - 1]
        target = text[i + ngram_order - 1]
        X.append([letter_index[w] for w in previous])
        Y.append(letter_index[target])
        examples.append((previous, target))

    return np.array(X), np.array(Y), examples


def prepare_data_training(path, ngram_order, test_size = 0.2):
    """
        Load, split, and transform text data into tensors for neural network and data for n-gram prediction.
        """
    text = load_text(path)
    train_text, test_text = train_test_split(text, test_size=test_size, shuffle=False)
    letter_index, vocabulary = build_vocabulary(text)

    X_train, Y_train, train_examples = create_dataset(train_text, letter_index, ngram_order)
    X_test, Y_test, test_examples = create_dataset(test_text, letter_index, ngram_order)
    X_train = torch.tensor(X_train, dtype=torch.long)
    Y_train = torch.tensor(Y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.long)
    Y_test = torch.tensor(Y_test, dtype=torch.long)

    return X_train, X_test, Y_train, Y_test, train_examples, test_examples, vocabulary



