import sys
import unittest
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE_DIR))

from grammar import Grammar
from parser import is_in_language, parse


NON_NORMALIZED_GRAMMAR = [
    "#ABNF V1.0 UTF-8;",
    "language en;",
    "public $S = $NP $VP;",
    "$NP = I;",
    "$NP = $Det $N;",
    "$VP = $V $NP $PP;",
    "$PP = $P $NP;",
    "$Det = the;",
    "$N = duck;",
    "$V = saw;",
    "$P = with;",
]


class TestRelaxedCNFParser(unittest.TestCase):
    def test_detects_non_normalized_grammar(self):
        grammar = Grammar(NON_NORMALIZED_GRAMMAR)
        self.assertFalse(grammar.is_relaxedCNF())

    def test_normalization_produces_relaxed_cnf(self):
        grammar = Grammar(NON_NORMALIZED_GRAMMAR)
        grammar.normalize_to_relaxed_cnf()

        self.assertTrue(grammar.is_relaxedCNF())
        self.assertTrue(any(rule.lhs.symbol.startswith("X") for rule in grammar.rules))

    def test_parser_accepts_sentence_after_normalization(self):
        grammar = Grammar(NON_NORMALIZED_GRAMMAR)
        grammar.normalize_to_relaxed_cnf()

        words = "I saw the duck with I".split()
        self.assertTrue(is_in_language(words, grammar))

    def test_parse_tree_is_denormalized(self):
        grammar = Grammar(NON_NORMALIZED_GRAMMAR)
        grammar.normalize_to_relaxed_cnf()

        trees = parse("I saw the duck with I".split(), grammar)

        self.assertEqual(len(trees), 1)
        tree_repr = repr(trees[0])
        self.assertIn("[$VP", tree_repr)
        self.assertNotIn("$X", tree_repr)
        self.assertIn("[$PP", tree_repr)


if __name__ == "__main__":
    unittest.main()
