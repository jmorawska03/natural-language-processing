import torch
import torch.nn as nn
import random

EPOCH = 8
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
EMBEDDING_DIM = 32


def evaluate(model, test_data, criterion, device):
    """
        Evaluate the sequence-to-sequence model performance on the test dataset using cross-entropy loss.
                """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for source, target in test_data:
            source = source.to(device)
            target = target.to(device)
            logits = model(source, target[:-1])
            loss = criterion(logits, target[1:])
            num_tokens = target[1:].size(0)
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    cross_entropy = total_loss / total_tokens
    print(f"Test: Cross entropy: {cross_entropy:.4f}")
    return cross_entropy


def train_neural_model(model, train_data, test_data, criterion, device, grapheme_to_idx, phoneme_to_idx):
    """
        Train the recurrent neural network parameters over a fixed number of epochs using the Adam optimizer.
        This core training loop applies Teacher Forcing on shuffled samples and outputs intermediate generation checks.
        """
    int_to_grapheme = {idx: g for g, idx in grapheme_to_idx.items()}
    int_to_phoneme = {idx: p for p, idx in phoneme_to_idx.items()}
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCH):
        model.train()
        total_loss = 0
        random.shuffle(train_data)

        for source, target in train_data:
            source = source.to(device)
            target = target.to(device)
            optimizer.zero_grad()
            logits = model(source, target[:-1])
            loss = criterion(logits, target[1:])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_data)
        print(f"Epoch {epoch + 1}/{EPOCH} | Loss: {avg_loss:.4f}")

        model.eval()
        with torch.no_grad():
            val_data = train_data[0]
            val_source = val_data[0].to(device)
            val_target = val_data[1].to(device)
            predicted_logits = model(val_source, val_target[:-1])
            predicted_indices = torch.argmax(predicted_logits, dim=1)
            word_str = "".join([int_to_grapheme[idx.item()] for idx in val_source])
            predicted_phones = " ".join([int_to_phoneme[idx.item()] for idx in predicted_indices if int_to_phoneme[idx.item()] not in ["<s>", "</s>"]])
            print(f"  forced:  {word_str} → {predicted_phones}")
            print("-" * 50)

    return evaluate(model, test_data, criterion, device)


def train(train_data, test_data, grapheme_to_idx, phoneme_to_idx, encoder_class, decoder_class, encdec_class, attn_encoder_class, attn_decoder_class, attn_encdec_class):
    """
        Initialize individual sub-networks and orchestrate the overall sequence-to-sequence setup pipeline.
        """
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("\n=== CLASSIC MODEL TRAINING ===")
    encoder = encoder_class(vocabulary_size=len(grapheme_to_idx), embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_SIZE)
    decoder = decoder_class(vocabulary_size=len(phoneme_to_idx), embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_SIZE)
    classic_model = encdec_class(encoder, decoder, phoneme_to_idx["<s>"], phoneme_to_idx["</s>"])
    train_neural_model(classic_model, train_data, test_data, criterion, device, grapheme_to_idx, phoneme_to_idx)
    print("\n=== ATTENTION MODEL TRAINING ===")
    attn_encoder = attn_encoder_class(vocabulary_size=len(grapheme_to_idx), embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_SIZE)
    attn_decoder = attn_decoder_class(vocabulary_size=len(phoneme_to_idx), embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_SIZE)
    attention_model = attn_encdec_class(attn_encoder, attn_decoder, sos_idx=phoneme_to_idx["<s>"], eos_idx=phoneme_to_idx["</s>"])
    train_neural_model(attention_model, train_data, test_data, criterion, device, grapheme_to_idx, phoneme_to_idx)
    return classic_model, attention_model