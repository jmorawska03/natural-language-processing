import argparse
from datetime import datetime
from pathlib import Path

from ngram import create_ngram_model, generator


COMMON_SEEDS = [
    # English
    "the",
    "and",
    "that",
    "have",
    "for",
    "not",
    "with",
    "you",
    "this",
    "but",
    "his",
    "from",
    "they",
    "say",
    "her",
    "she",
    "will",
    "one",
    "all",
    "would",
    "there is",
    "in the",
    "it is",
    "to be",
    "of the",
    "I am",
    "you are",
    "we have",
    # German
    "der",
    "die",
    "das",
    "und",
    "ist",
    "ich",
    "nicht",
    "sie",
    "mit",
    "sich",
    "auf",
    "ein",
    "eine",
    "wir",
    "werden",
    "haben",
    "dass",
    "den",
    "von",
    "zu",
    "in der",
    "das ist",
    "ich bin",
    "wir sind",
    "es ist",
    "nicht nur",
    "auf dem",
    "mit dem",
]


DEFAULT_N_VALUES = [2, 3, 4, 5, 6, 8, 10, 12, 15, 18]
DEFAULT_LOG_FILE = str(datetime.today()) + "ngram_experiment_log.txt"


def find_text_files():
    """Return local text files that are likely useful as training files."""
    return sorted(
        path
        for path in Path(".").glob("**/*.txt")
        if "__pycache__" not in path.parts
    )


def prefix_candidates(n):
    """Create candidate prefixes of length n - 1 from common words/phrases."""
    prefix_length = n - 1
    candidates = []

    for seed in COMMON_SEEDS:
        variants = {
            seed,
            seed.lower(),
            seed.upper(),
            seed.capitalize(),
            " " + seed,
            seed + " ",
        }

        for variant in variants:
            if len(variant) >= prefix_length:
                candidates.append(variant[:prefix_length])

    return list(dict.fromkeys(candidates))


def choose_prefix(model, n):
    """
    Pick a prefix for the given n-gram order.

    Common English/German words and phrases are tried first. If none occur in
    the model, fall back to a frequent prefix from the training text.
    """
    for prefix in prefix_candidates(n):
        if prefix in model:
            return prefix, "common seed"

    if not model:
        return None, "no model"

    prefix = max(model, key=lambda item: sum(model[item].values()))
    return prefix, "most frequent fallback"


def write_lines(log_file, lines):
    """Write a block of lines to the log file and print it to the terminal."""
    text = "\n".join(lines)
    print(text)
    with log_file.open("a", encoding="utf-8") as file:
        file.write(text)
        file.write("\n")


def run_experiments(files, n_values, length, log_file):
    """Run generation experiments for each file and n-gram order."""
    header = [
        "=" * 80,
        "N-GRAM EXPERIMENT LOG",
        f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"N values: {', '.join(str(n) for n in n_values)}",
        f"Generated characters per run: {length}",
        "=" * 80,
        "",
    ]
    log_file.write_text("\n".join(header), encoding="utf-8")

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        write_lines(
            log_file,
            [
                "=" * 80,
                f"FILE: {file_path}",
                f"Characters in training text: {len(text)}",
                "=" * 80,
            ],
        )

        for n in n_values:
            if n < 2:
                write_lines(
                    log_file,
                    [
                        "-" * 80,
                        f"N = {n}",
                        "Status: skipped",
                        "Reason: this generator expects a non-empty prefix",
                    ],
                )
                continue
            if len(text) < n:
                write_lines(
                    log_file,
                    [
                        "-" * 80,
                        f"N = {n}",
                        "Status: skipped",
                        "Reason: training text is shorter than n",
                    ],
                )
                continue

            model = create_ngram_model(text, n)
            prefix, prefix_source = choose_prefix(model, n)

            if prefix is None:
                write_lines(
                    log_file,
                    [
                        "-" * 80,
                        f"N = {n}",
                        "Status: skipped",
                        "Reason: no prefix available",
                    ],
                )
                continue

            generated = generator(model, prefix, length)
            write_lines(
                log_file,
                [
                    "-" * 80,
                    f"N = {n}",
                    f"Prefix used: {prefix!r}",
                    f"Prefix source: {prefix_source}",
                    "",
                    "Generated output:",
                    generated,
                    "",
                ],
            )

    print(f"\nLog written to: {log_file}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run several character-level n-gram text generation experiments."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Training text files. If omitted, all local .txt files are used.",
    )
    parser.add_argument(
        "-n",
        "--n-values",
        nargs="+",
        type=int,
        default=DEFAULT_N_VALUES,
        help=f"N values to test. Default: {DEFAULT_N_VALUES}",
    )
    parser.add_argument(
        "-l",
        "--length",
        type=int,
        default=300,
        help="Number of characters to generate for each experiment.",
    )
    parser.add_argument(
        "-o",
        "--log-file",
        type=Path,
        default=Path(DEFAULT_LOG_FILE),
        help=f"Path of the log file to write. Default: {DEFAULT_LOG_FILE}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    files = args.files or find_text_files()

    if not files:
        raise SystemExit("No text files found. Pass one or more .txt files.")

    missing = [path for path in files if not path.exists()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise SystemExit(f"File not found: {names}")

    run_experiments(files, args.n_values, args.length, args.log_file)


if __name__ == "__main__":
    main()
