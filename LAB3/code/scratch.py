import grammar
import parser

def pretty_print_semantic(sem, depth=0, label=""):
    """Pretty-print semantic representation with indentation"""
    indent = "  " * depth
    
    if isinstance(sem, tuple):
        if len(sem) > 0:
            rule_type = sem[0]
            print(f"{indent}{label}{rule_type}")
            for i, arg in enumerate(sem[1:], 1):
                pretty_print_semantic(arg, depth + 1, f"[{i}] ")
    else:
        print(f"{indent}{label}{sem}")

# Load grammar
with open("../data/telescope.srgs", "r") as f:
    gr = grammar.Grammar(f.readlines())

# Add semantic values
for rule in gr.rules:
    # === TERMINALS ===
    # Pronouns
    if str(rule.rhs[0]) == "I":
        rule.sem = "speaker"
    
    # Verbs
    elif str(rule.rhs[0]) == "saw":
        rule.sem = "see"
    elif str(rule.rhs[0]) == "duck":
        if str(rule.lhs) == "$V":
            rule.sem = "duck_action"
    
    # Nouns
    elif str(rule.rhs[0]) == "duck":
        if str(rule.lhs) == "$N":
            rule.sem = "duck_entity"
    elif str(rule.rhs[0]) == "telescope":
        rule.sem = "telescope_entity"
    
    # Determiners
    elif str(rule.rhs[0]) == "the":
        rule.sem = "DEF"
    elif str(rule.rhs[0]) == "a":
        rule.sem = "INDEF"
    elif str(rule.rhs[0]) == "my":
        rule.sem = "POSS_1SG"
    elif str(rule.rhs[0]) == "her":
        rule.sem = "POSS_3SG"
    
    # Prepositions
    elif str(rule.rhs[0]) == "with":
        rule.sem = "with"
    
    # === BINARY RULES ===
    elif len(rule.rhs) == 2:
        lhs = str(rule.lhs)
        rhs0 = str(rule.rhs[0])
        rhs1 = str(rule.rhs[1])
        
        # $NP = $Det $N
        if lhs == "$NP" and rhs0 == "$Det":
            rule.sem = lambda args: ("NP", args[0], args[1])
        
        # $VP = $V $NP
        elif lhs == "$VP" and rhs0 == "$V":
            rule.sem = lambda args: ("VP", args[0], args[1])
        
        # $VP = $VP $PP (VP modification)
        elif lhs == "$VP" and rhs0 == "$VP":
            rule.sem = lambda args: ("VP_MOD", args[0], args[1])
        
        # $NP = $NP $PP (NP modification)
        elif lhs == "$NP" and rhs0 == "$NP":
            rule.sem = lambda args: ("NP_MOD", args[0], args[1])
        
        # $PP = $P $NP
        elif lhs == "$PP":
            rule.sem = lambda args: ("PP", args[0], args[1])
        
        # $S = $NP $VP
        elif lhs == "$S":
            rule.sem = lambda args: ("S", args[0], args[1])

# Parse sentence
sentence = "I saw the duck with a telescope"
tokens = sentence.split()

print(f"Parsing: '{sentence}'")
print(f"Tokens: {tokens}\n")

results = parser.parse(tokens, gr)
print(f"Number of parse trees: {len(results)}\n")

for i, tree in enumerate(results, 1):
    print("=" * 70)
    print(f"PARSE TREE {i}:")
    print("=" * 70)
    
    print("\nSEMANTIC STRUCTURE (Pretty-printed):")
    print("-" * 70)
    pretty_print_semantic(tree.sem)
    
    print("\nSEMANTIC TUPLE (Raw):")
    print("-" * 70)
    print(tree.sem)
    
    print("\nSYNTACTIC TREE:")
    print("-" * 70)
    print(repr(tree))
    print()
