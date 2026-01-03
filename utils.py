import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
import re


def build_vocab(texts, max_vocab_size=20000):
    """Build vocabulary from texts."""
    word_counts = Counter()
    for text in texts:
        words = text.lower().split()
        word_counts.update(words)
    
    # Create vocabulary with special tokens
    vocab = {'<PAD>': 0, '<UNK>': 1}
    
    # Add most common words
    for word, count in word_counts.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)
    
    return vocab


def preprocess_text(text):
    """Basic text preprocessing."""
    # Convert to lowercase and remove extra whitespace
    text = text.lower().strip()
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s]', '', text)
    return text


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.unk_idx = vocab.get('<UNK>', 1)

    def encode(self, text):
        """Encode text to sequence of indices."""
        words = text.split()
        indices = [self.vocab.get(word, self.unk_idx) for word in words]
        # Return empty tensor with at least one element (padding) if empty
        if len(indices) == 0:
            indices = [0]  # Use padding token
        return torch.tensor(indices, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encode(self.texts[idx]), self.labels[idx]


def collate_fn(batch):
    """Collate function for DataLoader."""
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    texts = pad_sequence(texts, batch_first=True, padding_value=0)
    return texts, lengths, torch.tensor(labels, dtype=torch.float)
