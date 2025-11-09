"""
Training script for NER models.

This script:
1. Loads configuration and data
2. Builds vocabularies
3. Creates dataloaders
4. Initializes model (baseline or BiLSTM-CRF)
5. Trains the model
6. Evaluates on dev set after each epoch
7. Saves best model checkpoint
"""

import os
import argparse
import yaml
import torch
import torch.optim as optim
from pathlib import Path
import random
import numpy as np

from src.utils.vocab import build_vocabularies_from_file
from src.data.dataset import create_dataloader, print_data_statistics
from src.models.baseline_tagger import BaselineBiLSTMTagger
from src.models.bilstm_crf import BiLSTMCRF
from src.utils.metrics import compute_metrics, print_metrics
from src.utils.logging_utils import TrainingLogger, print_model_summary, print_config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config: dict) -> torch.device:
    """Get device for training."""
    device_config = config.get('device', 'auto')

    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)

    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return device


def train_epoch(model, dataloader, optimizer, device, gradient_clip=None):
    """
    Train for one epoch.

    Args:
        model: Model to train
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device
        gradient_clip: Gradient clipping value

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in dataloader:
        # Move batch to device
        token_ids = batch['token_ids'].to(device)
        label_ids = batch['label_ids'].to(device)
        mask = batch['mask'].to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Compute loss
        loss = model.loss(token_ids, label_ids, mask)

        # Backward pass
        loss.backward()

        # Gradient clipping
        if gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        # Update weights
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def evaluate(model, dataloader, device, label_vocab):
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate
        dataloader: Evaluation dataloader
        device: Device
        label_vocab: Label vocabulary for decoding

    Returns:
        (avg_loss, metrics) tuple
    """
    model.eval()
    total_loss = 0
    num_batches = 0

    all_true_tags = []
    all_pred_tags = []

    with torch.no_grad():
        for batch in dataloader:
            # Move batch to device
            token_ids = batch['token_ids'].to(device)
            label_ids = batch['label_ids'].to(device)
            mask = batch['mask'].to(device)

            # Compute loss
            loss = model.loss(token_ids, label_ids, mask)
            total_loss += loss.item()
            num_batches += 1

            # Get predictions
            pred_tag_ids = model.predict(token_ids, mask)

            # Convert to tag strings
            for i, (pred_ids, true_ids, m) in enumerate(zip(pred_tag_ids, label_ids, mask)):
                # Get actual length
                length = m.sum().item()

                # Decode predictions
                pred_tags = label_vocab.decode(pred_ids)

                # Decode true tags
                true_tags = label_vocab.decode(true_ids[:length].tolist())

                all_pred_tags.append(pred_tags)
                all_true_tags.append(true_tags)

    avg_loss = total_loss / num_batches if num_batches > 0 else 0

    # Compute metrics
    metrics = compute_metrics(all_true_tags, all_pred_tags)

    return avg_loss, metrics


def train(config_path: str, model_type: str = 'bilstm_crf'):
    """
    Main training function.

    Args:
        config_path: Path to configuration file
        model_type: Type of model ('baseline' or 'bilstm_crf')
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print_config(config)

    # Set random seed
    set_seed(config['random_seed'])

    # Create artifacts directory
    os.makedirs(config['artifacts']['save_dir'], exist_ok=True)

    # Get device
    device = get_device(config)

    # Print data statistics
    print_data_statistics(
        config['data']['train_file'],
        config['data']['dev_file'],
        config['data']['test_file']
    )

    # Build vocabularies from training data
    print("\nBuilding vocabularies...")
    word_vocab, label_vocab = build_vocabularies_from_file(
        config['data']['train_file'],
        min_word_freq=config['preprocessing']['min_word_freq'],
        pad_token=config['special_tokens']['pad_token'],
        unk_token=config['special_tokens']['unk_token']
    )

    # Save vocabularies
    vocab_path = config['artifacts']['vocab_file']
    word_vocab.save(vocab_path.replace('.pkl', '_word.pkl'))
    label_vocab.save(vocab_path.replace('.pkl', '_label.pkl'))

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader = create_dataloader(
        config['data']['train_file'],
        word_vocab,
        label_vocab,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        max_seq_length=config['preprocessing']['max_seq_length']
    )

    dev_loader = create_dataloader(
        config['data']['dev_file'],
        word_vocab,
        label_vocab,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False,
        max_seq_length=config['preprocessing']['max_seq_length']
    )

    # Initialize model
    print("\nInitializing model...")
    if model_type == 'baseline':
        model = BaselineBiLSTMTagger(
            vocab_size=len(word_vocab),
            num_tags=len(label_vocab),
            embedding_dim=config['model']['embedding_dim'],
            hidden_size=config['model']['hidden_size'],
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout'],
            pad_idx=word_vocab.pad_idx
        )
    else:  # bilstm_crf
        model = BiLSTMCRF(
            vocab_size=len(word_vocab),
            num_tags=len(label_vocab),
            embedding_dim=config['model']['embedding_dim'],
            hidden_size=config['model']['hidden_size'],
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout'],
            pad_idx=word_vocab.pad_idx,
            use_char_features=config['model']['use_char_features']
        )

    model = model.to(device)

    print_model_summary(model, len(word_vocab), len(label_vocab))

    # Initialize optimizer
    optimizer_type = config['training']['optimizer'].lower()
    if optimizer_type == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    elif optimizer_type == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    else:  # sgd
        optimizer = optim.SGD(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

    # Learning rate scheduler (optional)
    scheduler = None
    if config['training']['use_lr_scheduler']:
        if config['training']['lr_scheduler'] == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config['training']['lr_step_size'],
                gamma=config['training']['lr_gamma']
            )
        elif config['training']['lr_scheduler'] == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=config['training']['lr_gamma'],
                patience=3,
                verbose=True
            )

    # Training logger
    logger = TrainingLogger(log_interval=config['logging']['log_interval'])

    # Training loop
    print("\n" + "=" * 80)
    print(f"Training {model_type.upper()} model")
    print("=" * 80 + "\n")

    best_f1 = 0.0
    patience_counter = 0

    for epoch in range(1, config['training']['num_epochs'] + 1):
        import time
        epoch_start = time.time()

        # Train
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            gradient_clip=config['training']['gradient_clip']
        )

        # Evaluate on dev set
        dev_loss, dev_metrics = evaluate(model, dev_loader, device, label_vocab)

        epoch_time = time.time() - epoch_start

        # Log
        logger.log_epoch(epoch, train_loss, dev_loss, dev_metrics, epoch_time)

        # Update learning rate
        if scheduler is not None:
            if config['training']['lr_scheduler'] == 'plateau':
                scheduler.step(dev_metrics['f1'])
            else:
                scheduler.step()

        # Save best model
        if dev_metrics['f1'] > best_f1:
            best_f1 = dev_metrics['f1']
            patience_counter = 0

            # Save checkpoint
            checkpoint_path = config['artifacts']['model_checkpoint']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'config': config
            }, checkpoint_path)
            print(f"✓ Model saved to {checkpoint_path}")

        else:
            patience_counter += 1

        # Early stopping
        if config['training']['early_stopping']:
            if patience_counter >= config['training']['patience']:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

    # Final summary
    logger.log_final()

    print(f"\nTraining complete! Best dev F1: {best_f1:.4f}")
    print(f"Model saved to: {config['artifacts']['model_checkpoint']}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train NER model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Path to config file')
    parser.add_argument('--model', type=str, default='bilstm_crf',
                        choices=['baseline', 'bilstm_crf'],
                        help='Model type to train')

    args = parser.parse_args()

    train(args.config, args.model)


if __name__ == '__main__':
    main()
