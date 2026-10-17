import torch.nn as nn
import torch.nn.functional as F

HIDDEN_SIZE = 128
EMBEDDING_DIM = 8

class NeuralModel(nn.Module):
    """
        A feedforward neural network model.
        It predicts the next letters based on a fixed context of preceding letters.
        """
    def __init__(self, vocabulary_size, ngram_order, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.vocabulary_size = vocabulary_size
        self.ngram_order = ngram_order
        context_length = ngram_order - 1
        self.hidden_layer = nn.Linear(vocabulary_size * context_length, hidden_size)
        self.output_layer = nn.Linear(hidden_size, vocabulary_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
            Perform the forward pass.
            Convert inputs to one-hot vectors and pass them through the network.
            """
        x = F.one_hot(x, num_classes=self.vocabulary_size).float()
        x = x.reshape(x.size(0), -1)
        x = self.hidden_layer(x)
        x = self.relu(x)
        x = self.output_layer(x)
        return x


class EmbeddingNeuralModel(nn.Module):
    """
        A feedforward neural network model with a learned embedding layer.
        Each input token is mapped to a low-dimensional embedding before the
        fixed context is flattened and passed through the hidden layer.
        """
    def __init__(self, vocabulary_size, ngram_order, hidden_size=HIDDEN_SIZE, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.vocabulary_size = vocabulary_size
        self.ngram_order = ngram_order
        self.embedding_dim = embedding_dim
        context_length = ngram_order - 1
        self.embedding_layer = nn.Embedding(vocabulary_size, embedding_dim)
        self.hidden_layer = nn.Linear(embedding_dim * context_length, hidden_size)
        self.output_layer = nn.Linear(hidden_size, vocabulary_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
            Perform the forward pass.
            Convert token indices to embeddings and pass the concatenated
            context representation through the network.
            """
        x = self.embedding_layer(x)
        x = x.reshape(x.size(0), -1)
        x = self.hidden_layer(x)
        x = self.relu(x)
        x = self.output_layer(x)
        return x
