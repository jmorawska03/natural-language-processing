from grammar import *
from parse import *


def unary_non_terminals(cell, grammar):
    # Track if any new symbol is added in current iteration
    add_element = True

    while add_element:
        add_element = False # No changes in this iteration
        for rule in grammar.rules:
            # Check if the rule is a unary non terminal rule A → B
            if len(rule.rhs) == 1 and not rule.rhs[0].terminal:
                A = rule.lhs
                B = rule.rhs[0]
                # Add A (lhs) if it is not in the cell
                if B in cell and A not in cell:
                    cell.add(A)
                    add_element = True


def unary_non_terminals_tree(cell, grammar):
    # Track if any new symbol is added in current iteration
    add_element = True

    while add_element:
        add_element = False # No changes in this iteration
        for rule in grammar.rules:
            # Check if the rule is a unary non terminal rule A → B
            if len(rule.rhs) == 1 and not rule.rhs[0].terminal:
                A = rule.lhs
                B = rule.rhs[0]
                if B in cell:
                    for t in cell[B]:
                        # For unary rules, pass child's semantic value to parent
                        child_sem = t.sem
                        # If the rule has a semantic function, apply it to the child's semantic value
                        if rule.sem is not None:
                            parent_sem = lambda_substitute(rule.sem, child_sem)
                        else:
                            parent_sem = child_sem
                        
                        tree = ParseTree(A, [t], sem=parent_sem)
                        # Ensure uniqueness using hash and eq from ParseNode to avoid infinite loops
                        # A -> B and B -> A
                        if tree not in cell[A]:
                            cell[A].add(tree)
                            add_element = True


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
        # Apply unary closure to handle rules A -> B
        unary_non_terminals(table[i][i], grammar)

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
                unary_non_terminals(table[i][j], grammar)

    # Check if the "top" cell is filled with the start symbol, if so the sentenced can be produced with the grammar
    return grammar.start_symbol in table[0][n-1]


def parse(words: list, grammar: Grammar) -> list:
    # parses the list of words with grammar and returns the (possibly empty) list
    # of possible parses. The ordering of possible parses is arbitrary.
    # returns a list of ParseTree

    n = len(words)
    # Create a table of size n x n containing a dictionary:
    # non terminal -> list of parse trees
    table = [[defaultdict(set) for _ in range(n)] for _ in range(n)]

    # Fill the diagonal of the table with the rules producing the terminal symbols
    for i, word in enumerate(words):
        for rule in grammar.rules:
            if str(rule.rhs[0]) == word:
                # Assign semantic value from rule.sem to terminal node
                terminal_node = ParseNode(Symbol(word), [], sem=rule.sem)
                tree = ParseTree(rule.lhs, [terminal_node], sem=rule.sem)
                table[i][i][rule.lhs].add(tree)
        # Apply unary closure to handle rules A -> B
        unary_non_terminals_tree(table[i][i], grammar)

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
                                    # For binary rules (A → B C), compute semantic value
                                    # by applying rule.sem(left_child.sem, right_child.sem)
                                    if rule.sem is not None:
                                        parent_sem = lambda_substitute(rule.sem, (lt.sem, rt.sem))
                                    else:
                                        parent_sem = None
                                    
                                    tree = ParseTree(A, [lt, rt], sem=parent_sem)
                                    table[i][j][A].add(tree)
            unary_non_terminals_tree(table[i][j], grammar)

    # Return all parse trees from whole sentence
    # Apply denormalization to remove synthetic nodes created during normalization
    parse_trees = table[0][n - 1].get(grammar.start_symbol, [])
    denormalized_trees = [tree.denormalize() for tree in parse_trees]
    return denormalized_trees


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
