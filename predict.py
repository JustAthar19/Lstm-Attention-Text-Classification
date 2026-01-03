import torch
from models.lstm_attention import LSTMAttentionClassifier
from utils import preprocess_text
import os


def load_model(model_path='models/lstm_attention_model.pt'):
    """Load trained model and vocabulary."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    checkpoint = torch.load(model_path, map_location='cpu')
    vocab = checkpoint['vocab']
    
    model = LSTMAttentionClassifier(
        vocab_size=checkpoint['vocab_size'],
        embed_dim=checkpoint['embed_dim'],
        hidden_dim=checkpoint['hidden_dim']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, vocab


def predict(text, model, vocab, device='cpu'):
    """Predict label for a single text."""
    # Preprocess text
    processed_text = preprocess_text(text)
    words = processed_text.split()
    
    # Encode text
    unk_idx = vocab.get('<UNK>', 1)
    indices = [vocab.get(word, unk_idx) for word in words]
    
    if len(indices) == 0:
        indices = [0]  # Padding token
    
    # Convert to tensor
    x = torch.tensor([indices], dtype=torch.long).to(device)
    lengths = torch.tensor([len(indices)], dtype=torch.long)
    
    # Predict
    with torch.no_grad():
        logits, attn_weights = model(x, lengths)
        prob = torch.sigmoid(logits).item()
        prediction = 1 if prob > 0.5 else 0
    
    return prediction, prob, attn_weights


if __name__ == "__main__":
    import sys
    
    # Load model
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab = load_model()
    model = model.to(device)
    print("Model loaded successfully!")
    
    # Example predictions
    test_texts = [
        "this movie is amazing and wonderful",
        "terrible waste of time",
        "great film with excellent acting",
        "poor quality and bad script"
    ]
    
    print("\n" + "="*60)
    print("Example Predictions:")
    print("="*60)
    
    for text in test_texts:
        pred, prob, attn = predict(text, model, vocab, device)
        label = "Positive" if pred == 1 else "Negative"
        print(f"\nText: {text}")
        print(f"Prediction: {label} (confidence: {prob:.4f})")
    
    # Interactive mode
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        pred, prob, attn = predict(text, model, vocab, device)
        label = "Positive" if pred == 1 else "Negative"
        print(f"\n{'='*60}")
        print(f"Text: {text}")
        print(f"Prediction: {label} (confidence: {prob:.4f})")
    else:
        print("\n" + "="*60)
        print("To predict your own text, run:")
        print("python predict.py 'your text here'")

