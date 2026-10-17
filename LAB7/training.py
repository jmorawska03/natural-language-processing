from torch.utils.data import TensorDataset, DataLoader
from neural_model import *
from dataset import *
import math
import torch

EPOCH = 5
LEARNING_RATE = 0.001
BATCH_SIZE = 64

def evaluate(model, test_loader, criterion, label, device):
    """
        Evaluate the model performance on the test dataset using cross-entropy and perplexity.
        Iterate through the data in batches without calculating gradients.
        """
    model.eval()
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for batch_X, batch_Y in test_loader:
            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)
            logits = model(batch_X)
            loss = criterion(logits, batch_Y)
            batch_size = batch_Y.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size

    cross_entropy = total_loss / total
    perplexity = math.exp(cross_entropy)
    print(f"\nRESULTS FOR {label}:")
    print(f"Cross entropy: {cross_entropy:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
    return cross_entropy, perplexity


def train_neural_model(model, train_loader, test_loader, criterion, label, device):
    """
        Train one neural language model using cross-entropy loss.
        Process data in batches of 64 examples to optimize parameters over 5 epochs.
        """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCH):
        model.train()
        total_loss = 0

        for batch_X, batch_Y in train_loader:
            batch_X = batch_X.to(device)
            batch_Y = batch_Y.to(device)
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"{label} | Epoch {epoch + 1}/{EPOCH} | Loss: {avg_loss:.4f}")

    return evaluate(model, test_loader, criterion, label, device)


def train(path, ngram_order):
    """
        Train and evaluate the one-hot neural model and the embedding neural model.
        Returns the prepared examples so the n-gram baselines can be evaluated on
        the same train/test split.
        """
    X_train, X_test, Y_train, Y_test, train_examples, test_examples, vocabulary = prepare_data_training(path, ngram_order)
    train_dataset = TensorDataset(X_train, Y_train)
    test_dataset = TensorDataset(X_test, Y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    one_hot_model = NeuralModel(len(vocabulary), ngram_order)
    train_neural_model(one_hot_model, train_loader, test_loader, criterion, "NN MODEL (ONE-HOT)", device)

    embedding_model = EmbeddingNeuralModel(len(vocabulary), ngram_order)
    train_neural_model(embedding_model, train_loader, test_loader, criterion, f"NN MODEL (EMBEDDING DIM={EMBEDDING_DIM})", device)

    return train_examples, test_examples, vocabulary
