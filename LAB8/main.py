import sys
import torch

from dataset import prepare_datasets
from model import *
from training import train


def main():
    attention_checkpoint = sys.argv[1] if len(sys.argv) > 1 else "runs/attention.pt"
    data_path = "data/vm_ger-noacc.train.lex"
    train_data, test_data, grapheme_to_idx, phoneme_to_idx, idx_to_phoneme = prepare_datasets(data_path)
    classic_model, attention_model = train(train_data, test_data, grapheme_to_idx, phoneme_to_idx, Encoder, Decoder, EncoderDecoder, AttentionEncoder, AttentionDecoder, AttentionEncoderDecoder)
    torch.save(attention_model.state_dict(), attention_checkpoint)
    print(f"Saved attention model to {attention_checkpoint}")

if __name__ == "__main__":
    main()