from grammar import *
from parse import *


def is_in_language(words: list, grammar: Grammar) -> bool:
    # it is easier to start out with a parser that merely
    # checks if the sentence is in the language at all (without returning
    # the derivations).
    # eventually, once you have implemented parse() below,
    # you can simply write
    # "return len(parse(words, grammar)) > 0"

    n = len(words)
    # Create a List of length n containing n sets to store all possible non terminal symbols
    table = [[set() for _ in range(n)] for _ in range(n)]

    # Fill the diagonal of the table with the rules producing the terminal symbols
    for i, word in enumerate(words):
        for rule in grammar.rules:
            if str(rule.rhs[0]) == word:
                table[i][i].add(rule.lhs)

    # Visit every possible substring with increasing length, i.e. check if two nonterminals can be produced with a rule
    for length in range(2, n + 1):
            for i in range(n - length + 1):     # Start of substring
                j = i + length - 1              # End of substring

                # Check if the non terminals "below" the current cell can be produced with a rule
                for k in range(i, j):
                    for rule in grammar.rules:
                        if len(rule.rhs) == 2:
                            B, C = rule.rhs
                            if B in table[i][k] and C in table[k+1][j]:
                                table[i][j].add(rule.lhs)

    # Check if the "top" cell is filled with the start symbol, if so the sentenced can be produced with the grammar
    return grammar.start_symbol in table[0][n-1]


def parse(words: list, grammar: Grammar) -> list:
    # parses the list of words with grammar and returns the (possibly empty) list
    # of possible parses. The ordering of possible parses is arbitrary.
    # returns a list of ParseTree

    n = len(words)
    # Create a table of size n x n containing a dictionary:
    # non terminal -> list of parse trees
    table = [[defaultdict(list) for _ in range(n)] for _ in range(n)]

    # Fill the diagonal of the table with the rules producing the terminal symbols
    for i, word in enumerate(words):
        for rule in grammar.rules:
            if str(rule.rhs[0]) == word:
                tree = ParseTree(rule.lhs, [ParseNode(Symbol(word))])
                table[i][i][rule.lhs].append(tree)

    # Visit every possible substring with increasing length, combine results from smaller to build larger ones
    for length in range(2, n + 1):
        for i in range(n - length + 1):  # Start of substring
            j = i + length - 1  # End of substring

            # Check if non terminals from left and right subspans can be combined using a rule
            for k in range(i, j):
                left_side = table[i][k]
                right_side = table[k + 1][j]

                # Check all combinations of non terminals from left and right sides
                for B, left_trees in left_side.items():
                    for C, right_trees in right_side.items():
                        for rule in grammar.rule_map.get((B, C), []):
                            A = rule.lhs

                            # Combine left and right trees into new trees
                            for lt in left_trees:
                                for rt in right_trees:
                                    tree = ParseTree(A, [lt, rt])
                                    table[i][j][A].append(tree)

    # Return all parse trees from whole sentence
    return table[0][n - 1].get(grammar.start_symbol, [])


def example_telescope_parse():
    return \
        ParseTree(Symbol("$S"),
                  [ParseNode(Symbol("$NP"),
                             [ParseNode(Symbol("I"))]),
                   ParseNode(Symbol("$VP"),
                             [ParseNode(Symbol("$VP"),
                                        [ParseNode(Symbol("$V"),
                                                   [ParseNode(Symbol("saw"))]),
                                         ParseNode(Symbol("$NP"),
                                                   [ParseNode(Symbol("$Det"),
                                                              [ParseNode(Symbol("the"))]),
                                                    ParseNode(Symbol("$N"),
                                                              [ParseNode(Symbol("duck"))])])]),
                              ParseNode(Symbol("$PP"),
                                        [ParseNode(Symbol("$P"),
                                                   [ParseNode(Symbol("with"))]),
                                         ParseNode(Symbol("$NP"),
                                                   [ParseNode(Symbol("$Det"),
                                                              [ParseNode(Symbol("a"))]),
                                                    ParseNode(Symbol("$N"),
                                                              [ParseNode(Symbol("telescope"))])])])])])
