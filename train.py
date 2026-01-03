from tracemalloc import stop
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.lstm_attention import LSTMAttentionClassifier
from utils import TextDataset, collate_fn, build_vocab, preprocess_text
import os
import numpy as np
import csv
import re


def clean_html(text):
    """Remove HTML tags from text."""
    text = re.sub(r'<[^>]+>', '', text)
    return text


def load_data(data_path='data/IMDB Dataset.csv'):
    """Load data from CSV file. Expected format: review,sentiment columns."""
    texts = []
    labels = []
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    print(f"Loading data from {data_path}...")
    
    with open(data_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row_num, row in enumerate(reader, start=2):  # Start at 2 because row 1 is header
            try:
                # Get review text and sentiment
                review = row.get('review', '')
                sentiment = row.get('sentiment', '').lower().strip()
                
                if not review:
                    continue
                
                # Clean HTML tags
                review = clean_html(review)
                
                # Convert sentiment to binary label
                if sentiment == 'positive':
                    label = 1.0
                elif sentiment == 'negative':
                    label = 0.0
                else:
                    # Skip rows with invalid sentiment
                    print(f"Warning: Invalid sentiment '{sentiment}' at row {row_num}, skipping...")
                    continue
                
                # Preprocess text
                processed_text = preprocess_text(review)
                if not processed_text.strip():  # Skip empty texts after preprocessing
                    continue
                
                texts.append(processed_text)
                labels.append(label)
                
            except Exception as e:
                print(f"Error parsing row {row_num}: {e}")
                continue
    
    if len(texts) == 0:
        raise ValueError("No valid data loaded from CSV file. Please check the file format.")
    
    return texts, labels


def train_model():
    """Main training function."""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    texts, labels = load_data()
    print(f"Loaded {len(texts)} samples")
    
    # Build vocabulary
    print("Building vocabulary...")
    vocab = build_vocab(texts, max_vocab_size=20000)
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")
    
    # Create dataset
    dataset = TextDataset(texts, labels, vocab)
    
    # Split into train and validation (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # Create data loaders
    batch_size = 32
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    
    # Initialize model
    print("Initializing model...")
    model = LSTMAttentionClassifier(
        vocab_size=vocab_size,
        embed_dim=100,
        hidden_dim=128
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Training loop
    num_epochs = 10
    print(f"\nStarting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for x, lengths, y in train_loader:
            x, y = x.to(device), y.float().to(device)
            
            optimizer.zero_grad()
            logits, _ = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            predictions = (torch.sigmoid(logits) > 0.5).float()
            train_correct += (predictions == y).sum().item()
            train_total += y.size(0)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for x, lengths, y in val_loader:
                x, y = x.to(device), y.float().to(device)
                logits, _ = model(x, lengths)
                loss = criterion(logits, y)
                
                val_loss += loss.item()
                predictions = (torch.sigmoid(logits) > 0.5).float()
                val_correct += (predictions == y).sum().item()
                val_total += y.size(0)
        
        train_acc = train_correct / train_total if train_total > 0 else 0
        val_acc = val_correct / val_total if val_total > 0 else 0
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.4f}")
    
    # Save model
    model_path = 'models/lstm_attention_model.pt'
    os.makedirs('models', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab': vocab,
        'vocab_size': vocab_size,
        'embed_dim': 100,
        'hidden_dim': 128
    }, model_path)
    print(f"\nModel saved to {model_path}")
    
    return model, vocab


if __name__ == "__main__":
    train_model()
