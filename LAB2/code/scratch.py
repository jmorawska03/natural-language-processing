import grammar
import parser

with open("../data/telescope.srgs", "r") as f:
    lines = f.readlines()
    gr = grammar.Grammar(lines)

print(parser.example_telescope_parse().to_dot())

sentence = "I saw the duck with a telescope"
tokens = sentence.split(" ")

print("gr.is_CNF()", gr.is_CNF())  # should be false for the telescope grammar
print("parser.is_in_language(tokens, gr)", parser.is_in_language(tokens, gr))

parsing_results = parser.parse(tokens, gr)
# one of the parsing results should yield the same result as the example from above
assert repr(parser.example_telescope_parse()) in map(repr, parsing_results)
