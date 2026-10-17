import re

negations = {"not", "no", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "can't"}

def find_negation(text):
    """
        The function searches for negation words.
        After a negation is found, the next three words are
        marked with the prefix NOT_ so that the classifier can distinguish
        between normal and negated forms of words.
        """

    words = text.split()
    result = []
    word_negated = False
    word_remaining = 0

    for word in words:
        word_preprocessed = re.sub(r'[^\w\']', '', word.lower())

        if word_preprocessed in negations:
            word_negated = True
            word_remaining = 3
            result.append(word)
            continue

        if word_negated and word_remaining > 0:
            result.append("NOT_" + word)
            word_remaining -= 1

        else:
            result.append(word)

        if word_remaining == 0:
            word_negated = False

    return " ".join(result)