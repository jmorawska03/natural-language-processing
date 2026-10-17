#!/usr/bin/env python3
import argparse
import sys
import grammar, parser


def main():
    # Parse command-line arguments
    arg_parser = argparse.ArgumentParser(
        description="CYK Parser for Context-Free Grammars in Chomsky Normal Form",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py -f data/telescope.srgs -s "I saw the duck with a telescope"
  python main.py -f data/telescope.srgs -s "I saw the duck with a telescope" -v
  python main.py -f data/telescope.srgs -s "the duck" --verbose
        """
    )
    
    arg_parser.add_argument(
        "-f", "--file",
        required=True,
        metavar="GRAMMAR_FILE",
        help="Path to SRGS grammar file"
    )
    
    arg_parser.add_argument(
        "-s", "--sentence",
        required=True,
        metavar="SENTENCE",
        help="Sentence to parse (as string)"
    )
    
    arg_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print parse trees (default: False)"
    )
    
    args = arg_parser.parse_args()
    
    # Load grammar
    try:
        with open(args.file, "r") as f:
            lines = f.readlines()
            gr = grammar.Grammar(lines)
    except FileNotFoundError:
        print(f"Error: Grammar file '{args.file}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error loading grammar: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Check if grammar is in CNF
    is_cnf = gr.is_CNF()
    print(f"Grammar is in CNF: {is_cnf}")

    is_relaxed_cnf = gr.is_relaxedCNF()
    print(f"Grammar is in relaxed CNF: {is_relaxed_cnf}")

    if not is_relaxed_cnf:
        print("Normalizing grammar to relaxed CNF.\n")
        gr.normalize_to_relaxed_cnf()
    
    # Tokenize sentence
    tokens = args.sentence.split()
    # print(f"Input sentence: {args.sentence}")
    # print(f"Tokens: {tokens}\n")
    
    # Check if sentence is in language
    is_valid = parser.is_in_language(tokens, gr)
    print(f"Sentence is in language: {is_valid}")
    
    # If valid, find and display all parse trees
    if is_valid:
        parsing_results = parser.parse(tokens, gr)
        print(f"Number of parse trees found: {len(parsing_results)}")
        
        if args.verbose:
            print()
            for i, tree in enumerate(parsing_results, 1):
                print(f"--- Parse Tree {i} ---")
                print(tree.to_dot())
                print()


if __name__ == "__main__":
    main()
