import re
from collections import defaultdict
from typing import List, Tuple, Mapping


class Symbol:
    """symbols of the grammar"""

    terminal: bool
    symbol: str
    is_synthetic: bool  # True if this symbol was created during normalization

    def __init__(self, symbol: str, is_synthetic: bool = False):
        self.terminal = not symbol.startswith("$")
        self.symbol = symbol if self.terminal else symbol[1:]
        self.is_synthetic = is_synthetic

    def __repr__(self):
        return ("" if self.terminal else "$") + self.symbol

    def __eq__(self, other):
        return self.symbol == other.symbol and self.terminal == other.terminal

    def __hash__(self):
        return hash((self.symbol, self.terminal))


class GrammarRule:
    """
    simple sequence rule.
    We don't support anything more complex;
    alternatives will have to be split into multiple sub-rules """

    lhs: Symbol
    rhs: List[Symbol]  # it's a list of Symbols
    sem: object  # semantic representation (can be a lambda, string, or any callable/value)

    def __init__(self, lhs: Symbol, rhs: list, sem=None):
        self.lhs, self.rhs = lhs, rhs
        self.sem = sem

    def __eq__(self, other):
        return self.lhs == other.lhs and self.rhs == other.rhs

    def __repr__(self):
        return str(self.lhs) + " = " + " ".join([str(s) for s in self.rhs]) + ";"


class Grammar:
    language: str
    start_symbol: Symbol
    rules: List[GrammarRule]  # list of GrammarRules
    symbols: Mapping[str, Symbol]  # map from strings to symbols
    rule_map: Mapping[tuple, GrammarRule] # map from RHSs to the matching rules

    """initialize a new grammar from a srgs grammar file"""
    def __init__(self, lines, grammar_format="SRGS"):  # FIXME: maybe implement JSGF import in the future
        assert grammar_format == "SRGS", "illegal format descriptor: {}".format(grammar_format)
        self.rules = []
        self.symbols = {}
        lines = [re.sub("//.*$", "", line) for line in lines]  # remove comment lines
        lines = [line.strip() for line in lines if not re.match(r"^ *$", line)]  # remove empty lines
        assert lines.pop(0).lower() == "#abnf v1.0 utf-8;", "maybe something is wrong with header?"
        lang = re.match(r"language\s+(\S*)\s*;", lines.pop(0).lower())
        assert lang and len(lang.groups()) == 1, "cannot find correct language tag: {}".format(lang)
        self.language = lang.group(0)
        for line in lines:
            match = re.match(r"((?:public)?)\s*(\$\S+)\s*=\s*(.*)\s*;", line)
            assert match and len(match.groups()) == 3, "cannot parse line {}".format(line)
            is_public = match.group(1) != ""
            lhs = self.get_symbol(match.group(2))
            rhs = [self.get_symbol(s) for s in re.split(r"\s+", match.group(3))]
            rule = GrammarRule(lhs, rhs)
            self.rules.append(rule)
            if is_public:
                self.start_symbol = lhs
        self.build_rule_map()

    def build_rule_map(self):
        self.rule_map = defaultdict(lambda: [])
        for r in self.rules:
            self.rule_map[tuple(r.rhs)].append(r)


    def get_symbol(self, symbol: str, is_synthetic: bool = False):
        if symbol not in self.symbols:
            self.symbols[symbol] = Symbol(symbol, is_synthetic)
        return self.symbols[symbol]

    def normalize_to_relaxed_cnf(self):
        """
        Normalize the grammar to the relaxed Chomsky Normal Form (CNF).

        1. Replace terminals in right-hand sides with length > 1
        by synthetic non-terminals.

        2. Split rules with more than 2 symbols on the right-hand side
        into binary rules.
        Example:
            A -> B C D   becomes   A -> B X1, X1 -> C D
        """

        new_rules = []
        synthetic_counter = 0

        # Reuse the same synthetic non-terminal for the same terminal symbol
        # whenever that terminal appears inside a multi-symbol RHS.
        # Example: if 'und' appears multiple times, always reuse the same X_Tk.
        terminal_symbol_map = {}

        # Step 1: Replace terminals in RHS of length > 1
        # Examples:
        #   A -> a        stays unchanged
        #   A -> B        stays unchanged
        #   A -> a b      becomes A -> X_T1 X_T2
        #   A -> B a C    becomes A -> B X_T1 C
        #
        rules_after_step1 = []

        for rule in self.rules:
            lhs = rule.lhs
            rhs = rule.rhs

            # unary rules A -> a and A -> B and rules with epsilon symbol may remain
            if len(rhs) <= 1:
                rules_after_step1.append(rule)
                continue

            # For RHS of length > 1, replace every terminal by a synthetic NT
            new_rhs = []
            for symbol in rhs:
                if symbol.terminal:
                    term_key = symbol.symbol

                    # Create one reusable synthetic NT for this terminal if needed
                    if term_key not in terminal_symbol_map:
                        synthetic_counter += 1
                        new_nt = self.get_symbol(
                            f"$X_T{synthetic_counter}",
                            is_synthetic=True
                        )
                        terminal_symbol_map[term_key] = new_nt

                        # Add lexical rule: X_Tk -> terminal
                        new_rules.append(GrammarRule(new_nt, [symbol]))

                    new_rhs.append(terminal_symbol_map[term_key])
                else:
                    new_rhs.append(symbol)

            rules_after_step1.append(GrammarRule(lhs, new_rhs))

        # Step 2: Binarize rules with more than 2 RHS symbols
        # Example:
        #   A -> B C D E
        # becomes:
        #   A  -> B X1
        #   X1 -> C X2
        #   X2 -> D E
        #
        rules_after_step2 = []

        for rule in rules_after_step1:
            lhs = rule.lhs
            rhs = rule.rhs

            # Already short enough
            if len(rhs) <= 2:
                rules_after_step2.append(rule)
                continue

            # Split long RHS into binary rules
            # Example: A -> B C D E becomes:
            #   A -> B X1
            #   X1 -> C X2
            #   X2 -> D E
            # The loop builds this chain step by step from left to right.
            current_lhs = lhs

            for i in range(len(rhs) - 2):
                synthetic_counter += 1
                new_nt = self.get_symbol(
                    f"$X{synthetic_counter}",
                    is_synthetic=True
                )

                # current_lhs -> rhs[i] new_nt
                rules_after_step2.append(
                    GrammarRule(current_lhs, [rhs[i], new_nt])
                )

                current_lhs = new_nt

            # Final binary rule
            rules_after_step2.append(
                GrammarRule(current_lhs, [rhs[-2], rhs[-1]])
            )

        # store rules and build rule map
        self.rules = new_rules + rules_after_step2
        self.build_rule_map()

    def __repr__(self):
        return "#ABNF V1.0 utf-8\n" + \
               "language " + self.language + "\n" + \
               "\n".join([str(r) if r.lhs != self.start_symbol else "public " + str(r) for r in self.rules])

    def is_CNF(self) -> bool:
        start = self.start_symbol

        # Check if start symbol produces epsilon
        start_produces_epsilon = False

        for r in self.rules:
            lhs = r.lhs
            rhs = r.rhs
            # print(self.rule_map)
            # print("----------")
            # print(self.rules)
            # print("----------")
            # print(self.symbols)
            # print(type(rhs))
            # print(type(lhs))

            # LHS must be a non-terminal
            if lhs.terminal == True:
                return False

            # --- Case 1: ε-production ---
            if len(rhs) == 0 or (len(rhs) == 1 and rhs[0].terminal and rhs[0].symbol == "ε"):
                if lhs != start:
                    return False
                start_produces_epsilon = True

            # --- Case 2: A → a ---
            elif len(rhs) == 1:
                # Valid, since there is only symbol for the given production rule
                symbol = rhs[0]
                if symbol.terminal == False:
                    return False

            # --- Case 3: A → BC ---
            elif len(rhs) == 2:
                B, C = rhs
                if B.terminal == True or C.terminal == True:
                    return False

            # --- Invalid ---
            else:
                return False

        # --- Extra rule: start symbol must not appear on RHS if it produces ε ---
        if start_produces_epsilon:
            for rhs in self.rule_map.keys():
                if start in rhs:
                    return False

        return True

    
    def is_relaxedCNF(self) -> bool:
        for r in self.rules:
            lhs = r.lhs
            rhs = r.rhs

            # LHS must be a non-terminal
            if lhs.terminal == True:
                return False

            # Relaxed CNF allows unary terminal and unary non-terminal rules.
            if len(rhs) == 1:
                continue

            # Binary rules may only produce non-terminals.
            elif len(rhs) == 2:
                if rhs[0].terminal or rhs[1].terminal:
                    return False

            # Epsilon and longer right-hand sides are not part of relaxed CNF here.
            else:
                return False
            
        return True
