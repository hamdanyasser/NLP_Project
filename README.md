# Domain-Specific Named Entity Recognition with BiLSTM-CRF

A complete end-to-end implementation of a **BiLSTM-CRF model** for **biomedical Named Entity Recognition (NER)** built with PyTorch. This project recognizes disease and chemical entities in biomedical text using the BC5CDR dataset.

## Project Overview

This project implements a state-of-the-art sequence labeling system for domain-specific NER using:

- **BiLSTM Encoder**: Captures bidirectional context from token sequences
- **CRF Layer**: Models label dependencies for optimal sequence prediction
- **BIO Tagging Scheme**: Represents entity boundaries and types
- **Domain**: Biomedical literature (diseases and chemicals)

The implementation includes:
- A baseline BiLSTM tagger (without CRF) for comparison
- Complete data preprocessing pipeline
- Training and evaluation scripts
- Comprehensive metrics (precision, recall, F1 - overall and per-entity)
- Educational, well-documented code suitable for NLP course projects

## Domain & Dataset

**Domain**: Biomedical NER

**Dataset**: BC5CDR (BioCreative V Chemical Disease Relation)
- **Source**: [BC5CDR Corpus](http://www.biocreative.org/tasks/biocreative-v/track-3-cdr/)
- **Entity Types**:
  - `Chemical`: Chemical compounds and drugs
  - `Disease`: Disease names and conditions
- **Format**: PubMed abstracts with expert annotations
- **Size**: ~1,500 abstracts split into train/dev/test sets

**Tagging Scheme**: BIO (Beginning, Inside, Outside)
- `B-Chemical`: Beginning of a chemical entity
- `I-Chemical`: Inside a chemical entity
- `B-Disease`: Beginning of a disease entity
- `I-Disease`: Inside a disease entity
- `O`: Outside any entity

## Project Structure

```
.
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── config/
│   └── config.yaml            # Hyperparameters and configuration
├── data/
│   ├── raw/                   # Original dataset files
│   └── processed/             # Preprocessed BIO-tagged files
│       ├── train.txt
│       ├── dev.txt
│       └── test.txt
├── src/
│   ├── data/
│   │   ├── preprocess.py      # Convert raw data to BIO format
│   │   └── dataset.py         # PyTorch Dataset and DataLoader
│   ├── models/
│   │   ├── baseline_tagger.py # Simple BiLSTM tagger (no CRF)
│   │   ├── bilstm_crf.py      # Main BiLSTM-CRF model
│   │   └── layers.py          # CRF layer implementation
│   ├── training/
│   │   ├── train.py           # Training loop and checkpointing
│   │   └── eval.py            # Evaluation on test set
│   └── utils/
│       ├── metrics.py         # NER metrics (P/R/F1)
│       ├── vocab.py           # Vocabulary management
│       └── logging_utils.py   # Logging utilities
├── notebooks/
│   └── exploration.ipynb      # EDA and visualization
├── reports/
│   ├── report_outline.md      # Academic report structure
│   ├── experiments.md         # Experiment logs
│   └── predictions.txt        # Sample predictions (after eval)
├── scripts/
│   ├── run_train.sh           # Training script
│   └── run_eval.sh            # Evaluation script
└── artifacts/
    ├── vocab.pkl              # Saved vocabularies
    └── best_model.pt          # Best model checkpoint
```

## Setup

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. Clone the repository:
```bash
cd /home/user/NLP_Project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Data Preparation

Download the BC5CDR dataset and place it in `data/raw/`. The dataset should contain:
- `CDR_TrainingSet.BioC.xml` or similar files
- Alternatively, use the preprocessed files if provided

Then preprocess the data:
```bash
python -m src.data.preprocess
```

This will create BIO-formatted files in `data/processed/`:
- `train.txt`
- `dev.txt`
- `test.txt`

Each file has one token per line with format: `TOKEN TAG`, sentences separated by blank lines.

### 2. Train Baseline Model

Train a simple BiLSTM tagger without CRF:
```bash
python -m src.training.train --config config/config.yaml --model baseline
```

### 3. Train BiLSTM-CRF Model

Train the main BiLSTM-CRF model:
```bash
python -m src.training.train --config config/config.yaml --model bilstm_crf
```

Or use the provided script:
```bash
bash scripts/run_train.sh
```

Training will:
- Display progress for each epoch
- Evaluate on dev set after each epoch
- Save the best model based on dev F1 score to `artifacts/best_model.pt`
- Log training metrics

### 4. Evaluate on Test Set

Evaluate the trained model:
```bash
python -m src.training.eval --config config/config.yaml --model bilstm_crf
```

Or use:
```bash
bash scripts/run_eval.sh
```

This will output:
- Overall precision, recall, and F1 scores
- Per-entity metrics (Chemical, Disease)
- Predictions saved to `reports/predictions.txt`

## Configuration

Edit `config/config.yaml` to modify:

**Data Settings**:
- Dataset paths
- Train/dev/test splits

**Model Hyperparameters**:
- `embedding_dim`: Word embedding dimension (default: 100)
- `hidden_size`: BiLSTM hidden size (default: 256)
- `num_layers`: Number of BiLSTM layers (default: 2)
- `dropout`: Dropout rate (default: 0.5)
- `use_char_features`: Enable character-level features (default: false)

**Training Settings**:
- `batch_size`: Batch size (default: 32)
- `learning_rate`: Learning rate (default: 0.001)
- `num_epochs`: Training epochs (default: 30)
- `gradient_clip`: Gradient clipping value (default: 5.0)
- `optimizer`: Optimizer type (default: adam)

## Model Architecture

### BiLSTM-CRF

```
Input Tokens → Word Embeddings → BiLSTM → Linear → CRF → Predicted Tags
                     ↓
              [Optional: Char Features]
```

**Components**:
1. **Embedding Layer**: Maps tokens to dense vectors
2. **BiLSTM**: Processes sequences in both directions
3. **Linear Projection**: Maps hidden states to tag space
4. **CRF Layer**:
   - Models transition probabilities between tags
   - Uses Viterbi algorithm for optimal decoding
   - Enforces valid tag sequences (e.g., I-Disease cannot follow B-Chemical)

### Baseline Model

Same as BiLSTM-CRF but without the CRF layer:
- Uses softmax + cross-entropy loss
- Makes independent per-token predictions
- Useful for measuring CRF contribution

## Evaluation Metrics

The project reports:

1. **Entity-Level Metrics** (strict matching):
   - Precision: % of predicted entities that are correct
   - Recall: % of gold entities that were found
   - F1 Score: Harmonic mean of precision and recall

2. **Per-Entity-Type Metrics**:
   - Separate P/R/F1 for Chemical and Disease entities

3. **Confusion Analysis**:
   - Common errors and misclassifications

## Expected Results

Typical performance on BC5CDR test set:

| Model | Precision | Recall | F1 Score |
|-------|-----------|--------|----------|
| Baseline BiLSTM | ~82% | ~78% | ~80% |
| BiLSTM-CRF | ~86% | ~84% | ~85% |

The CRF layer typically provides 3-5% F1 improvement by modeling tag dependencies.

## Development

### Adding New Features

To add character-level features:
1. Set `use_char_features: true` in `config/config.yaml`
2. The model will automatically concatenate char-CNN embeddings

### Using Pretrained Embeddings

To use pretrained Word2Vec embeddings:
1. Download embeddings (e.g., BioWordVec for biomedical domain)
2. Update `pretrained_embeddings_path` in config
3. The model will initialize with these weights

### Custom Datasets

To use a different NER dataset:
1. Format your data in BIO format (one token per line)
2. Update paths in `config/config.yaml`
3. Modify `src/data/preprocess.py` if needed for your format
4. Run the pipeline normally

## Files Description

### Core Implementation Files

- **src/models/layers.py**: CRF layer with forward-backward algorithm and Viterbi decoding
- **src/models/bilstm_crf.py**: Main model combining BiLSTM encoder with CRF
- **src/models/baseline_tagger.py**: Baseline model for comparison
- **src/data/dataset.py**: PyTorch Dataset handling padding and batching
- **src/utils/metrics.py**: Entity-level evaluation metrics

### Utility Files

- **src/utils/vocab.py**: Vocabulary building and index mapping
- **src/utils/logging_utils.py**: Progress bars and logging
- **src/training/train.py**: Training loop with checkpointing
- **src/training/eval.py**: Test set evaluation

## References

This implementation is based on:

1. **BiLSTM-CRF Architecture**:
   - Lample et al. (2016): "Neural Architectures for Named Entity Recognition"
   - Ma & Hovy (2016): "End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF"

2. **BC5CDR Dataset**:
   - Li et al. (2016): "BioCreative V CDR task corpus"

3. **CRF Layer**:
   - Lafferty et al. (2001): "Conditional Random Fields"

## License

This is an educational project for NLP coursework.

## Acknowledgments

- BC5CDR dataset creators
- PyTorch team for the excellent framework
- Course instructors and teaching materials

## Troubleshooting

**Issue**: Out of memory during training
- **Solution**: Reduce `batch_size` or `hidden_size` in config

**Issue**: Slow training
- **Solution**: Enable GPU in PyTorch, reduce dataset size for testing

**Issue**: Poor performance
- **Solution**: Increase `num_epochs`, tune `learning_rate`, try pretrained embeddings

## Contact

For questions about this project, please refer to the course materials or reach out to your instructor.

---

**Note**: This project is designed for educational purposes to demonstrate BiLSTM-CRF implementation for sequence labeling tasks.
