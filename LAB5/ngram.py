import random

def create_ngram_model(text, n):
    """
    Build a character-level n-gram model from the given text.

    The model maps each prefix of length n - 1 to a dictionary of possible
    next characters and their occurrence counts.
    """
    model = {}

    for i in range(len(text) - n + 1):
        ngram = text[i: i + n]
        prefix = ngram[:-1]
        next_character = ngram[-1]

        if prefix not in model:
            model[prefix] = {}
        model[prefix][next_character] = model[prefix].get(next_character, 0) + 1
    # print(model)
    return model

def weights_next_char(char_counts):
    """
    Choose one next character randomly, weighted by its observed count.

    Characters that occurred more often after a prefix are more likely to be
    selected.
    """
    char = list(char_counts.keys())
    weights = list(char_counts.values())
    return random.choices(char, weights = weights)[0]


def generator(model, prefix, length):
    """
    Generate text from an n-gram model, starting with the given prefix.

    The function repeatedly chooses a likely next character, appends it to the
    result, and updates the prefix by shifting one character to the right.
    """
    result = list(prefix)

    for _ in range(length):
        if prefix not in model:
            break

        next_character = weights_next_char(model[prefix])
        result.append(next_character)
        prefix = prefix[1:] + next_character

    return "".join(result)