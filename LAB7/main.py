import argparse
from training import train
from ngram_model import estimate_model_from_examples, assess_examples

def main():
    arg_parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py -f data/merkel-de.txt -n 4 
        """
    )

    arg_parser.add_argument(
        "-f", "--file",
        required=True,
        help="Path to input text file"
    )

    arg_parser.add_argument(
        "-n",
        type=int,
        required=True,
        help="Order of n-gram"
    )

    args = arg_parser.parse_args()
    train_examples, test_examples, vocabulary = train(args.file, args.n)

    model = estimate_model_from_examples(train_examples, args.n, vocabulary, discount="standard")
    print("\nRESULTS FOR N-GRAM MODEL (STANDARD):")
    assess_examples(model, test_examples)
    model = estimate_model_from_examples(train_examples, args.n, vocabulary, discount="laplace")
    print("\nRESULTS FOR N-GRAM MODEL (LAPLACE):")
    assess_examples(model, test_examples)


if __name__ == "__main__":
    main()