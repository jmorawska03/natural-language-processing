import argparse
import sys
from ngram import create_ngram_model, generator

def main():
    arg_parser = argparse.ArgumentParser(
        description="Text production with N-Grams",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py -f data/merkel-de.txt -n 4 -p wir -l 50
  python main.py -f data/dialoge-de.txt -n 11 -p vielleicht -l 800
  python main.py -f data/shakespeare-en.txt -n 5 -p lord -l 540
        """
    )

    arg_parser.add_argument(
        "-f", "--file",
        required=True,
        metavar="TEXT_FILE",
        help="Path to input text file"
    )

    arg_parser.add_argument(
        "-n",
        type=int,
        required=True,
        metavar="N",
        help="Order of n-gram"
    )

    arg_parser.add_argument(
        "-p", "--prefix",
        required=True,
        metavar="PREFIX",
        help="Initial prefix"
    )

    arg_parser.add_argument(
        "-l", "--length",
        type=int,
        required=True,
        metavar="LENGTH",
        help="Number of characters to be produced"
    )

    args = arg_parser.parse_args()

    if len(args.prefix) != args.n - 1:
        arg_parser.error("Prefix length must be exactly N-1")

    try:
        with open(args.file, "r") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"Error: GFile '{args.file}' not found.", file=sys.stderr)
        sys.exit(1)

    model = create_ngram_model(text, args.n)
    result = generator(model, args.prefix, args.length)
    print(result)


if __name__ == "__main__":
    main()