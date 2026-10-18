# Natural Language Processing Labs
A collection of laboratory assignments developed for the Natural Language Processing course. The repository covers finite-state transducers, grapheme-to-phoneme conversion, context-free grammar parsing, n-gram and neural language modeling, and sentiment classification. It explores both rule-based and data-driven approaches to language processing, including neural encoder-decoder architectures with attention.

## Technologies and Environment
* **Language:** Python
* **NLP Methods:** Finite-State Transducers, Grapheme-to-Phoneme conversion, context-free grammar parsing, n-gram language modeling, neural language modeling, sentiment analysis.
* **Algorithms:** CKY parsing, Chomsky Normal Form, Edit Distance, Naïve Bayes.
* **Neural Networks:** Fixed-context language models, token embeddings, encoder-decoder architectures, attention mechanisms.
* **Evaluation Metrics:** Cross-entropy, Phoneme Error Rate, precision, recall, F-measure, accuracy.
* **Tools and Libraries:** PyTorch, Sequitur G2P, WEKA, Graphviz, Perl, XML.
* **Data Processing:** Pronunciation lexica, text corpora, ARFF datasets.

## Implemented Labs
**Lab 1: Finite-State Transducers and Grapheme-to-Phoneme Conversion**
* **Description:** Explores finite-state transducers for morphological analysis and generation, as well as data-driven pronunciation modeling using Sequitur G2P.
* **Mechanics:** Constructs and consolidates transducers for German verb morphology, applies a matching algorithm to analyze word forms, and trains G2P models using pronunciation lexica. Converts transducer representations into XML and Graphviz DOT format.
* **Evaluation:** Examines morphological analyses, compares pronunciation predictions across training iterations, evaluates alternative spellings,tests the transcription of German words and personal names.

**Lab 2: Context-Free Grammar Parsing — CKY Algorithm**
* **Description:** Implements a parser for context-free grammars in Chomsky Normal Form, using specified SRGS format.
* **Mechanics:** Implements CNF validation and the CKY algorithm to determine whether a sentence belongs to a grammar's language. Extends the parser to generate all possible derivations as trees.
* **Evaluation:** Checks sentence membership and examines alternative results produced using Graphviz.

**Lab 3: Grammar Normalization and Semantic Parsing**
* **Description:** Extends the CKY parser to support grammars that are not in Chomsky Normal Form and explores the integration of semantic analysis into syntactic parsing.
* **Mechanics:** Introduces unary productions and relaxed CNF, transforms grammar rules into a suitable normal form, and extends parse-tree structures to remove auxiliary nodes. Develops an approach to representing semantic information using lambda calculus.
* **Evaluation:** Validates parsing with normalized grammars, checks parse-tree reconstruction according to the original grammar, and outlines how semantic representations can be constructed and combined.

**Lab 4: Edit Distance and Data-Based Training in Sequitur**
* **Description:** Investigates the implementation of edit distance in Sequitur G2P and examines the data flow involved in model training, refinement, and application.
* **Mechanics:** Analyzes the computation of edit-distance matrices and alignment programs, calculates the distance and phoneme error rate, and traces the processing of pronunciation data during initial training, model refinement, and transcription.
* **Evaluation:** Compares reference and hypothesis phoneme sequences and examines how pronunciation evidence is aggregated.

**Lab 5: Character-Level Language Modeling Using N-grams**
* **Description:** Implements a generator that produces sequences resembling a given text corpus using an n-gram language model.
* **Mechanics:** Extracts n-grams from an input, identifies candidate continuations for a given prefix, and randomly selects the next character based on observed frequencies. Updates it iteratively to generate text of a specified length.
* **Evaluation:** Compares results across different corpora and orders, investigates the effects of text characteristics, and discusses alternative data representations in terms of runtime and memory requirements.

**Lab 6: Sentiment Analysis and Text Classification**
* **Description:** Develops and evaluates sentiment classification models for restaurant reviews labeled as positive or negative, using the WEKA machine learning environment.
* **Mechanics:** Preprocesses review text using bag-of-words representations, trains a Naïve Bayes classifier, and evaluates its performance using 10-fold cross-validation. Experiments with options such as stopword removal and stemming, compares alternative algorithms, and implements negation marking as an additional step.
* **Evaluation:** Analyzes results using confusion matrices, accuracy, precision, recall, and F-measure. Compares performance, investigates the effects of preprocessing and negation handling, and examines differences in runtime and classification effectiveness.

**Lab 7: Neural Language Modeling**
* **Description:** Implements a fixed-context neural language model trained on text data and compares its performance with a n-gram approach.
* **Mechanics:** Trains a neural network to predict the next token based on a fixed-length context, using a softmax activation function to obtain a probability distribution over possible next characters. Extends it with an embedding layer that represents input as low-dimensional vectors.
* **Evaluation:** Compares language model performance using cross-entropy, investigates the impact of learned embeddings on prediction quality, and evaluates the differences.

**Lab 8: Attention-Based Encoder-Decoder for Grapheme-to-Phoneme Conversion**
* **Description:** Extends an encoder-decoder neural network with an attention mechanism for mapping written words to their phonetic representations.
* **Mechanics:** Trains the model on pronunciation dictionaries used in previous laboratories and integrates an attention layer to calculate the relevance of input characters when predicting output. Visualizes scores to examine the alignment between graphemes and phonemes during transcription.
* **Evaluation:** Tests the model on German words, analyzes patterns during prediction, and documents the architecture.