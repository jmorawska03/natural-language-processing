import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
        Initialize and run the Encoder network to aggregate sequential input tokens into a single hidden state.
        Processes the source character sequence step by step to build a compressed context vector.
        """
    def __init__(self, vocabulary_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim)
        self.rnn = nn.GRU(embedding_dim, hidden_dim)

    def forward(self, x):
        embedding = self.embedding(x).unsqueeze(1)
        _, hidden = self.rnn(embedding)
        return hidden


class Decoder(nn.Module):
    """
        Initialize and run the Decoder network to generate the next token distribution given the current token and hidden state.
        Utilize a linear output layer mapped over the target vocabulary to produce logits for each sequential step.
        """
    def __init__(self, vocabulary_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim)
        self.rnn = nn.GRU(embedding_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocabulary_size)

    def forward(self, x, hidden):
        embedding = self.embedding(x)
        embedding = embedding.unsqueeze(1)
        outputs, hidden = self.rnn(embedding, hidden)
        logits = self.output(outputs[0, 0])
        return logits, hidden


class EncoderDecoder(nn.Module):
    """
        Initialize and run the sequence-to-sequence wrapper to map source sequences to target sequences.
        Connect both sub-networks by transferring the final encoder hidden state directly into the decoder.
        """
    def __init__(self, encoder, decoder, sos_idx, eos_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx

    def forward(self, source, target):
        hidden = self.encoder(source)
        input_token = torch.tensor([self.sos_idx], device=source.device)
        outputs = []

        for t in range(len(target)):
            logits, hidden = self.decoder(input_token, hidden)
            outputs.append(logits)
            input_token = target[t].unsqueeze(0)

        return torch.stack(outputs, dim=0)


class AttentionEncoder(nn.Module):
    """
    Encoder that outputs intermediate representations for all tokens to support attention.
    """
    def __init__(self, vocabulary_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim)
        self.rnn = nn.GRU(embedding_dim, hidden_dim)

    def forward(self, x):
        embedding = self.embedding(x).unsqueeze(1)
        encoder_outputs, hidden = self.rnn(embedding)
        return encoder_outputs, hidden


class AttentionDecoder(nn.Module):
    """
    Decoder utilizing a Linear Attention layer to dynamically weight encoder representations.
    """
    def __init__(self, vocabulary_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim)
        self.attention_weights = nn.Linear(hidden_dim * 2, 1)
        self.rnn = nn.GRU(embedding_dim + hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocabulary_size)

    def forward(self, x, hidden, encoder_outputs, return_attention=False):
        embedding = self.embedding(x).unsqueeze(1)
        seq_len = encoder_outputs.size(0)
        hidden_expanded = hidden.repeat(seq_len, 1, 1)
        combined = torch.cat((hidden_expanded, encoder_outputs), dim=2)
        raw_weights = self.attention_weights(combined).squeeze(2).squeeze(1)
        attention_weights = F.softmax(raw_weights, dim=0)
        context = torch.sum(encoder_outputs * attention_weights.unsqueeze(1).unsqueeze(2), dim=0, keepdim=True)
        rnn_input = torch.cat((embedding, context), dim=2)
        outputs, hidden = self.rnn(rnn_input, hidden)
        logits = self.output(outputs[0, 0])
        if return_attention:
            return logits, hidden, attention_weights
        return logits, hidden


class AttentionEncoderDecoder(nn.Module):
    """
    Sequence-to-Sequence wrapper coordinating the complete Attention generation pipeline.
    """
    def __init__(self, encoder, decoder, sos_idx, eos_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx

    def forward(self, source, target):
        encoder_outputs, hidden = self.encoder(source)
        input_token = torch.tensor([self.sos_idx], device=source.device)
        outputs = []

        for t in range(len(target)):
            logits, hidden = self.decoder(input_token, hidden, encoder_outputs)
            outputs.append(logits)
            input_token = target[t].unsqueeze(0)

        return torch.stack(outputs, dim=0)

    def predict_with_attention(self, source, max_len=30):
        encoder_outputs, hidden = self.encoder(source)
        input_token = torch.tensor([self.sos_idx], device=source.device)
        predicted = []
        attentions = []

        for _ in range(max_len):
            logits, hidden, attention = self.decoder(
                input_token, hidden, encoder_outputs, return_attention=True
            )
            next_token = torch.argmax(logits).unsqueeze(0)
            token_id = next_token.item()
            if token_id == self.eos_idx:
                break
            predicted.append(token_id)
            attentions.append(attention.detach().cpu())
            input_token = next_token

        if attentions:
            attentions = torch.stack(attentions, dim=0)
        else:
            attentions = torch.empty(0, source.size(0))
        return predicted, attentions
