import math
import random

vocab = set()
start_symbol = "<s>"
end_symbol = "</s>"


def ngrams_from_text(f, N):
    global vocab
    for line in f.readlines():
        prefix = [start_symbol] * (N - 1)
        symbols = list(line.rstrip()) + [end_symbol]

        for last in symbols:
            vocab.add(last)
            yield prefix, last
            prefix.append(last)
            prefix.pop(0)


def get_base_node(model, prefix, autocreate=False):
    node = model
    for c in prefix:
        if c not in node:
            node[c] = {}
        node = node[c]
    return node


def add_ngram_to_model(model, prefix, last):
    base = get_base_node(model, prefix, autocreate=True)
    if last not in base:
        base[last] = 0
    base[last] += 1


def all_nodes(model, N):
    if N == 0:
        yield model
    else:
        for m in model.values():
            yield from all_nodes(m, N - 1)


def standard_normalize_counts(model, N):
    for base in all_nodes(model, N - 1):
        all_count = sum(base.values())
        for sym in list(base.keys()):
            base[sym] /= all_count


def laplace_normalize_counts(model, N):
    for base in all_nodes(model, N - 1):
        all_count = sum(base.values()) + len(vocab)
        for sym in list(base.keys()):
            base[sym] += 1
            base[sym] /= all_count


def normalize_counts(model, N, discount="laplace"):
    if discount == "laplace":
        laplace_normalize_counts(model, N)
    else:
        standard_normalize_counts(model, N)


def estimate_model(source, N, discount="laplace"):
    model = {}

    with open(source, "r", encoding="utf-8") as f:
        ngram_source = ngrams_from_text(f, N)
        for prefix, last in ngram_source:
            add_ngram_to_model(model, prefix, last)
    normalize_counts(model, N, discount)
    return model



def get_probability(model, prefix, last):
    discount = model.get("__discount_type__", "laplace")
    base = get_base_node(model, prefix)

    if base == {} or (len(base) == 1 and "__discount_type__" in base):
        if discount == "laplace":
            return 1 / len(vocab)
        return 1e-12

    if last not in base:
        if discount == "laplace":
            known_next_chars = len([k for k in base.keys() if k != "__discount_type__"])
            return 1 / (known_next_chars + len(vocab))
        return 1e-12
    return base[last]


def assess(model, sentence, N):
    prefix = [start_symbol] * (N - 1)
    sumcrossentropy = 0
    sentence = list(sentence) + [end_symbol]

    for symbol in sentence:
        prob = get_probability(model, prefix, symbol)
        sumcrossentropy -= math.log(prob)
        #print(f"prob of {symbol} is {prob},\tcross-entropy is {-math.log2(prob)}.")
        prefix.append(symbol)
        prefix.pop(0)
    avgcrossentropy = sumcrossentropy / len(sentence)
    return round(avgcrossentropy, 4), round(math.exp(avgcrossentropy), 4)


def assess_examples(model, examples):
    sumcrossentropy = 0

    for prefix, target in examples:
        prob = get_probability(model, prefix, target)
        sumcrossentropy -= math.log(prob)
    avgcrossentropy = sumcrossentropy / len(examples)
    print(f"Cross-entropy: {round(avgcrossentropy, 4)}")
    print(f"Perplexity: {round(math.exp(avgcrossentropy), 4)}")
    return round(avgcrossentropy, 4), round(math.exp(avgcrossentropy), 4)


def estimate_model_from_examples(examples, N, vocabulary, discount="laplace"):
    global vocab
    vocab = set(vocabulary)
    model = {}

    for prefix, target in examples:
        add_ngram_to_model(model, prefix, target)
    normalize_counts(model, N, discount)

    model["__discount_type__"] = discount
    return model


def generate(model, N):
    prefix = [start_symbol] * (N - 1)
    next_char = "\0"

    while next_char != end_symbol:
        symbols = list(vocab)
        weights = [get_probability(model, prefix, v) for v in symbols]
        next_char = random.choices(population=symbols, weights=weights, k=1)[0]
        prefix.append(next_char)
        prefix.pop(0)
        yield next_char