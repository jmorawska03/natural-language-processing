import argparse
from preprocessing import find_negation


def main():
    arg_parser = argparse.ArgumentParser(
        description="Text preprocessing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py -f data/Restaurant_Reviews.arff -o data/Restaurant_Reviews_Neg.arff
        """
    )

    arg_parser.add_argument(
        "-f",
        required=True,
        metavar="INPUT_FILE",
        help="Path to input text file"
    )

    arg_parser.add_argument(
        "-o",
        required=True,
        metavar="OUTPUT_FILE",
        help="Path to output text file"
    )

    args = arg_parser.parse_args()

    with open(args.f, "r") as f:
        lines = f.readlines()
    new_lines = []

    for line in lines:
        if line.startswith("'") or line.startswith('"'):
            line = line.strip()
            review_part, label_part = line.rsplit(",", 1)
            quote = review_part[0]
            review = review_part[1:-1]
            new_review = find_negation(review)
            line = f"{quote}{new_review}{quote},{label_part}\n"
        new_lines.append(line)

    with open(args.o, "w") as f:
        f.writelines(new_lines)

if __name__ == "__main__":
    main()