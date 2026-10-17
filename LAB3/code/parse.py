from grammar import Symbol
from operator import itemgetter

_node_id = 0  # counter to ensure that _next_node_id() will create unique IDs


def _next_node_id():
    global _node_id
    _node_id += 1
    return _node_id


def lambda_substitute(lambda_expr, arg):
    """
    Substitute an argument for the variable in the body of a lambda expression.
    
    Assumes lambda_expr is a callable (lambda function or similar).
    Returns the result of applying the lambda to the argument.
    """
    if callable(lambda_expr):
        return lambda_expr(arg)
    else:
        # If it's not callable, return it as-is
        return lambda_expr


class ParseNode:
    """a parse node consists of the constituent symbol (for non-terminals) or the terminal symbol"""
    id: int
    symbol: Symbol
    productions: list  # of ParseNode or empty (for terminal symbols)
    sem: object  # semantic representation

    def __init__(self, symbol: Symbol, productions: list = [], sem=None):
        self.id = _next_node_id()
        self.symbol = symbol
        assert symbol.terminal == (len(productions) == 0), "a terminal can't produce anything {} !".format(symbol)
        self.productions = productions
        self.sem = sem

    def _to_dot_productions(self):
        output = ""
        for p in self.productions:
            output += str(self.id) + " [label=\"" + self.symbol.symbol + "\"];\n"
            output += str(self.id) + " -> " + str(p.id) + ";\n"
            output += p._to_dot_productions()
        return output

    def collect_terminals(self):
        if self.symbol.terminal:
            return [(self.id, self.symbol)]
        else:
            return sum([p.collect_terminals() for p in self.productions], start=[])

    def __repr__(self):
        return "[" + repr(self.symbol) + " " + " ".join(map(repr, self.productions)) + "]" if self.productions else repr(self.symbol)

    def __hash__(self):
        return hash((self.symbol, tuple(self.productions)))

    def __eq__(self, other):
        # Type comparing
        if not isinstance(other, ParseNode):
            return False
        # Symbol comparing
        if self.symbol != other.symbol:
            return False
        # Number of productions
        if len(self.productions) != len(other.productions):
            return False
        return all(p1 == p2 for p1, p2 in zip(self.productions, other.productions))
        

class ParseTree(ParseNode):
    """a parse tree is just a regular node that also knows how to draw itself"""

    def to_dot(self):
        output = "digraph parsetree {\n"
        output += self._to_dot_terminals_subgraph()
        output += "rankdir=\"TB\";\n" + \
                  str(self.id) +";\n" \
                  "node [shape=\"none\"]\n" \
                  "edge [style=\"solid\"];\n"
        output += self._to_dot_productions()
        output += "}"
        return output

    def _to_dot_terminals_subgraph(self):
        terminals = self.collect_terminals()
        output = "{\n" \
                 "rankdir=\"LR\";\n" \
                 "node [shape=\"box\"];\n" \
                 "edge [style=\"invis\"];\n" \
                 "rank=\"same\";\n"
        for id,s in terminals:
            output += str(id) + " [label=\"" + str(s.symbol) + "\"];\n"
        output += " -> ".join(map(str, map(itemgetter(0), terminals)))
        output += ";\n}\n"
        return output
    
    def denormalize(self):
        """
        Remove synthetic nodes created during grammar normalization.

        Example:
            Original: VP → V NP PP
            Normalized: VP → V X1, X1 → NP PP
            Parse tree would have an extra X1 node
            After denormalize(): X1 node is removed, children are added to VP to retrieve original
        
        Returns: A new ParseTree with synthetic nodes removed
        """
        # Start the recursive cleanup from the root of the parse tree.
        return self._denormalize_recursive()
    
    def _denormalize_recursive(self):
        """
        Recursively clean up synthetic nodes in the tree.
        
        Algorithm:
        1. Process all children recursively first (bottom-up)
        2. Check if current node is synthetic
        3. If synthetic and has children: hoist children to replacement node
        4. If not synthetic: keep node but use cleaned children
        """

        # First denormalize every child. Synthetic children may disappear and
        # return multiple nodes, so we collect everything into one flat list.
        cleaned_children = []
        for child in self.productions:
            cleaned_child = self._denormalize_node(child)
            if isinstance(cleaned_child, list):
                cleaned_children.extend(cleaned_child)
            else:
                cleaned_children.append(cleaned_child)

        # Synthetic non-terminals are helper nodes introduced by CNF conversion.
        # They should not remain in the final tree, so we return only their children.
        if self.symbol.is_synthetic:
            return cleaned_children

        # Real grammar symbols stay in the tree and receive the cleaned children.
        return ParseTree(self.symbol, cleaned_children)

    @classmethod
    def _denormalize_node(cls, node):
        # ParseTree nodes can reuse the tree-specific recursive logic above.
        if isinstance(node, ParseTree):
            return node._denormalize_recursive()

        # Terminal leaves are already minimal and only need to be copied.
        if node.symbol.terminal:
            return ParseNode(node.symbol)

        # Non-terminal ParseNode children are cleaned recursively in the same way
        # as ParseTree children: flatten synthetic descendants where necessary.
        cleaned_children = []
        for child in node.productions:
            cleaned_child = cls._denormalize_node(child)
            if isinstance(cleaned_child, list):
                cleaned_children.extend(cleaned_child)
            else:
                cleaned_children.append(cleaned_child)

        # If a non-tree node is synthetic, remove the wrapper and hoist its children.
        if node.symbol.is_synthetic:
            return cleaned_children

        # Otherwise rebuild the original node type with its denormalized children.
        return ParseNode(node.symbol, cleaned_children)