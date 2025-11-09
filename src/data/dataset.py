"""
PyTorch Dataset and DataLoader for NER tasks.

This module provides:
- NERDataset class for loading BIO-formatted data
- Collate function for batching variable-length sequences
- DataLoader creation utilities
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
import numpy as np

from src.utils.vocab import Vocabulary, LabelVocabulary


class NERDataset(Dataset):
    """
    PyTorch Dataset for NER data in BIO format.

    Args:
        filepath: Path to BIO-formatted file
        word_vocab: Word vocabulary
        label_vocab: Label vocabulary
        max_seq_length: Maximum sequence length (for truncation)
    """

    def __init__(self,
                 filepath: str,
                 word_vocab: Vocabulary,
                 label_vocab: LabelVocabulary,
                 max_seq_length: Optional[int] = None):
        self.filepath = filepath
        self.word_vocab = word_vocab
        self.label_vocab = label_vocab
        self.max_seq_length = max_seq_length

        # Load data
        self.sentences = []
        self.labels = []
        self._load_data()

    def _load_data(self) -> None:
        """Load sentences and labels from file."""
        current_tokens = []
        current_labels = []

        with open(self.filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:  # Sentence boundary
                    if current_tokens:
                        # Truncate if needed
                        if self.max_seq_length:
                            current_tokens = current_tokens[:self.max_seq_length]
                            current_labels = current_labels[:self.max_seq_length]

                        self.sentences.append(current_tokens)
                        self.labels.append(current_labels)
                        current_tokens = []
                        current_labels = []
                else:
                    parts = line.split('\t')
                    if len(parts) == 2:
                        token, label = parts
                        current_tokens.append(token)
                        current_labels.append(label)

            # Don't forget last sentence
            if current_tokens:
                if self.max_seq_length:
                    current_tokens = current_tokens[:self.max_seq_length]
                    current_labels = current_labels[:self.max_seq_length]
                self.sentences.append(current_tokens)
                self.labels.append(current_labels)

        print(f"Loaded {len(self.sentences)} sentences from {self.filepath}")

    def __len__(self) -> int:
        """Return number of sentences."""
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Args:
            idx: Index of sample

        Returns:
            Dictionary with 'tokens', 'labels', and 'length'
        """
        tokens = self.sentences[idx]
        labels = self.labels[idx]

        # Convert to indices
        token_ids = self.word_vocab.encode(tokens)
        label_ids = self.label_vocab.encode(labels)

        return {
            'token_ids': torch.tensor(token_ids, dtype=torch.long),
            'label_ids': torch.tensor(label_ids, dtype=torch.long),
            'length': len(tokens)
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]],
               pad_token_id: int,
               pad_label_id: int) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching variable-length sequences.

    Args:
        batch: List of samples from NERDataset
        pad_token_id: Padding index for tokens
        pad_label_id: Padding index for labels

    Returns:
        Dictionary with padded batches and masks
    """
    # Get sequences
    token_ids = [item['token_ids'] for item in batch]
    label_ids = [item['label_ids'] for item in batch]
    lengths = [item['length'] for item in batch]

    # Find max length in this batch
    max_len = max(lengths)

    # Pad sequences
    padded_tokens = []
    padded_labels = []
    masks = []

    for tokens, labels, length in zip(token_ids, label_ids, lengths):
        # Padding needed
        padding_length = max_len - length

        # Pad tokens
        padded_token = torch.cat([
            tokens,
            torch.full((padding_length,), pad_token_id, dtype=torch.long)
        ])
        padded_tokens.append(padded_token)

        # Pad labels
        padded_label = torch.cat([
            labels,
            torch.full((padding_length,), pad_label_id, dtype=torch.long)
        ])
        padded_labels.append(padded_label)

        # Create mask (1 for real tokens, 0 for padding)
        mask = torch.cat([
            torch.ones(length, dtype=torch.bool),
            torch.zeros(padding_length, dtype=torch.bool)
        ])
        masks.append(mask)

    # Stack into batches
    batch_tokens = torch.stack(padded_tokens)
    batch_labels = torch.stack(padded_labels)
    batch_masks = torch.stack(masks)
    batch_lengths = torch.tensor(lengths, dtype=torch.long)

    return {
        'token_ids': batch_tokens,
        'label_ids': batch_labels,
        'mask': batch_masks,
        'lengths': batch_lengths
    }


def create_dataloader(filepath: str,
                      word_vocab: Vocabulary,
                      label_vocab: LabelVocabulary,
                      batch_size: int = 32,
                      shuffle: bool = False,
                      max_seq_length: Optional[int] = None,
                      num_workers: int = 0) -> DataLoader:
    """
    Create a DataLoader for NER data.

    Args:
        filepath: Path to BIO-formatted file
        word_vocab: Word vocabulary
        label_vocab: Label vocabulary
        batch_size: Batch size
        shuffle: Whether to shuffle data
        max_seq_length: Maximum sequence length
        num_workers: Number of workers for data loading

    Returns:
        DataLoader instance
    """
    dataset = NERDataset(
        filepath=filepath,
        word_vocab=word_vocab,
        label_vocab=label_vocab,
        max_seq_length=max_seq_length
    )

    # Create collate function with vocabulary pad indices
    def collate_wrapper(batch):
        return collate_fn(
            batch,
            pad_token_id=word_vocab.pad_idx,
            pad_label_id=label_vocab.pad_idx
        )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_wrapper,
        num_workers=num_workers
    )

    return dataloader


def get_data_statistics(filepath: str) -> Dict[str, float]:
    """
    Compute statistics about the dataset.

    Args:
        filepath: Path to BIO-formatted file

    Returns:
        Dictionary with statistics
    """
    sentence_lengths = []
    label_counts = {}

    current_tokens = []
    current_labels = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_tokens:
                    sentence_lengths.append(len(current_tokens))
                    for label in current_labels:
                        label_counts[label] = label_counts.get(label, 0) + 1
                    current_tokens = []
                    current_labels = []
            else:
                parts = line.split('\t')
                if len(parts) == 2:
                    token, label = parts
                    current_tokens.append(token)
                    current_labels.append(label)

        if current_tokens:
            sentence_lengths.append(len(current_tokens))
            for label in current_labels:
                label_counts[label] = label_counts.get(label, 0) + 1

    stats = {
        'num_sentences': len(sentence_lengths),
        'avg_length': np.mean(sentence_lengths) if sentence_lengths else 0,
        'max_length': max(sentence_lengths) if sentence_lengths else 0,
        'min_length': min(sentence_lengths) if sentence_lengths else 0,
        'label_distribution': label_counts
    }

    return stats


def print_data_statistics(train_file: str, dev_file: str, test_file: str) -> None:
    """
    Print statistics for train, dev, and test sets.

    Args:
        train_file: Path to training file
        dev_file: Path to development file
        test_file: Path to test file
    """
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)

    for split_name, filepath in [("Train", train_file), ("Dev", dev_file), ("Test", test_file)]:
        stats = get_data_statistics(filepath)
        print(f"\n{split_name} Set:")
        print(f"  Sentences: {stats['num_sentences']}")
        print(f"  Avg length: {stats['avg_length']:.2f} tokens")
        print(f"  Max length: {stats['max_length']} tokens")
        print(f"  Min length: {stats['min_length']} tokens")
        print(f"  Label distribution:")
        for label, count in sorted(stats['label_distribution'].items()):
            print(f"    {label}: {count}")

    print("=" * 60)
