# CYK Parser: CFG Parsing with Chomsky Normal Form

A Python implementation of the CYK (Cocke-Younger-Kasami) parsing algorithm for context-free grammars in Chomsky Normal Form.

## Features

- **`Grammar.is_CNF()`**: Validates whether a grammar is in CNF
- **`is_in_language()`**: Checks if a sentence can be derived from the grammar
- **`parse()`**: Generates all possible parse trees for a sentence

## Quick Start

```bash
python code/main.py -f ../data/telescope.srgs -s "I saw the duck with a telescope" -v
```

Options:
- `-f, --file`: Path to SRGS grammar file (required)
- `-s, --sentence`: Sentence to parse (required)
- `-v, --verbose`: Print all parse trees (optional)

## Implementation Details

### Grammar (grammar.py)

**`is_CNF()`** validates that all production rules follow CNF constraints:
- A → a (single terminal)
- A → B C (two non-terminals)
- No ε-rules
- Start symbol only on left-hand side

### CYK Algorithm (parser.py)

**`is_in_language(words, grammar) → bool`**

Checks if a word sequence can be derived from the grammar using dynamic programming. Time complexity: O(n³ × |G|).

**`parse(words, grammar) → List[ParseTree]`**

Extends CYK to track all possible parse trees, returning complete derivations.

### Parse Trees (parse.py)

- **`ParseNode`**: Represents a tree node (terminal or non-terminal)
- **`ParseTree`**: Extended ParseNode with visualization via GraphViz DOT format

## Example: Structural Ambiguity

The sentence "I saw the duck with a telescope" has **two valid parse trees**:

**Tree 1**: "with telescope" modifies "duck"
- The prepositional phrase (PP) is part of the NP

**Tree 2**: "with telescope" modifies "saw"
- The PP is part of the VP

Both interpretations are grammatically correct—this is structural ambiguity.

## Grammar Format (SRGS)

The `telescope.srgs` file uses [Speech Recognition Grammar Format (SRGS)](https://www.w3.org/TR/speech-grammar/):

```
$S = $NP $VP;          # Sentence
$NP = "I" | $Det $N | $NP $PP;  # Noun phrase
$VP = $V $NP | $VP $PP;         # Verb phrase
$PP = $P $NP;                   # Prepositional phrase
$Det = "the" | "a";             # Determiner
$N = "duck" | "telescope";      # Noun
$V = "saw";                     # Verb
$P = "with" | "in";             # Preposition
```
