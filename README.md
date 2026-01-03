# LSTM Attention Text Classification

A PyTorch implementation of text classification using LSTM with attention mechanism.

## Project Structure

```
.
├── models/
│   ├── lstm_attention.py    # LSTM with attention model
│   └── lstm_attention_model.pt  # Saved model (after training)
├── data/                     # Data directory
│   └── train.txt            # Training data (optional)
├── train.py                 # Training script
├── utils.py                 # Utility functions (dataset, vocab building)
└── requirements.txt         # Python dependencies
```

## Features

- **Bidirectional LSTM**: Captures context from both directions
- **Attention Mechanism**: Focuses on important parts of the text
- **Efficient Padding**: Uses packed sequences for better performance
- **Binary Classification**: Classifies text into positive/negative (or any binary labels)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

The training script expects data in one of these formats:

1. **Tab-separated**: `label\ttext`
2. **Comma-separated**: `label,text`
3. **Plain text**: If no separator, it will try to infer labels

Example `data/train.txt`:
```
1	this movie is amazing
0	terrible waste of time
1	great film with excellent acting
0	poor quality and bad script
```

If no data file is provided, the script will generate sample data automatically.

## Usage

### Training

Simply run:
```bash
python train.py
```

The script will:
1. Load data from `data/train.txt` (or create sample data)
2. Build vocabulary from the texts
3. Split data into train/validation sets (80/20)
4. Train the model for 10 epochs
5. Save the trained model to `models/lstm_attention_model.pt`

### Model Architecture

- **Embedding Layer**: Maps word indices to dense vectors (100 dimensions)
- **Bidirectional LSTM**: 128 hidden units per direction (256 total)
- **Attention Layer**: Learns to focus on important words
- **Output Layer**: Single neuron for binary classification

### Hyperparameters

You can modify these in `train.py`:
- `vocab_size`: Maximum vocabulary size (default: 20000)
- `embed_dim`: Embedding dimension (default: 100)
- `hidden_dim`: LSTM hidden dimension (default: 128)
- `batch_size`: Batch size (default: 32)
- `lr`: Learning rate (default: 1e-3)
- `num_epochs`: Number of training epochs (default: 10)

## Model Output

During training, you'll see:
- Training loss and accuracy
- Validation loss and accuracy
- Model will be saved after training completes

## Example Output

```
Using device: cpu
Loading data...
Loaded 20 samples
Building vocabulary...
Vocabulary size: 156
Initializing model...
Model parameters: 2,625,857

Starting training for 10 epochs...
Epoch 1/10
  Train Loss: 0.6234 | Train Acc: 0.6250
  Val Loss: 0.5891 | Val Acc: 0.7500
...
```

## Notes

- The model uses binary cross-entropy loss for binary classification
- Padding token (index 0) is used for sequences shorter than the batch maximum
- Unknown words are mapped to `<UNK>` token (index 1)
- The model automatically handles variable-length sequences using packed sequences

