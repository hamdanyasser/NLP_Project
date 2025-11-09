"""
BiLSTM-CRF model for Named Entity Recognition.

This is the main model combining:
- Word embeddings (random or pretrained)
- Bidirectional LSTM encoder
- CRF layer for sequence labeling
- Optional character-level features
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional

from src.models.layers import CRF, CharCNN


class BiLSTMCRF(nn.Module):
    """
    BiLSTM-CRF model for NER.

    Args:
        vocab_size: Size of word vocabulary
        num_tags: Number of tags
        embedding_dim: Dimension of word embeddings
        hidden_size: Hidden size of LSTM
        num_layers: Number of LSTM layers
        dropout: Dropout rate
        pad_idx: Padding index for embeddings and labels
        pretrained_embeddings: Optional pretrained embeddings
        use_char_features: Whether to use character-level features
        num_chars: Number of unique characters (if using char features)
        char_embedding_dim: Dimension of character embeddings
        char_hidden_size: Size of character-level features
    """

    def __init__(self,
                 vocab_size: int,
                 num_tags: int,
                 embedding_dim: int = 100,
                 hidden_size: int = 256,
                 num_layers: int = 2,
                 dropout: float = 0.5,
                 pad_idx: int = 0,
                 pretrained_embeddings: Optional[torch.Tensor] = None,
                 use_char_features: bool = False,
                 num_chars: int = 0,
                 char_embedding_dim: int = 30,
                 char_hidden_size: int = 50):
        super(BiLSTMCRF, self).__init__()

        self.vocab_size = vocab_size
        self.num_tags = num_tags
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.pad_idx = pad_idx
        self.use_char_features = use_char_features

        # Word embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        # Initialize with pretrained embeddings if provided
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        # Character-level features (optional)
        if use_char_features:
            assert num_chars > 0, "num_chars must be provided if use_char_features=True"
            self.char_cnn = CharCNN(
                num_chars=num_chars,
                char_embedding_dim=char_embedding_dim,
                char_hidden_size=char_hidden_size
            )
            lstm_input_size = embedding_dim + char_hidden_size
        else:
            self.char_cnn = None
            lstm_input_size = embedding_dim

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # BiLSTM encoder
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
            batch_first=True
        )

        # Linear projection to tag space
        # *2 because bidirectional
        self.hidden2tag = nn.Linear(hidden_size * 2, num_tags)

        # CRF layer
        self.crf = CRF(num_tags=num_tags, pad_idx=pad_idx)

    def _get_lstm_features(self, token_ids: torch.Tensor, mask: torch.Tensor,
                           char_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get BiLSTM features (emissions for CRF).

        Args:
            token_ids: Token IDs, shape (batch_size, seq_len)
            mask: Mask for valid positions, shape (batch_size, seq_len)
            char_ids: Character IDs, shape (batch_size, seq_len, max_word_len)

        Returns:
            Emission scores, shape (batch_size, seq_len, num_tags)
        """
        # Word embeddings
        # Shape: (batch_size, seq_len, embedding_dim)
        word_embeds = self.embedding(token_ids)

        # Concatenate character features if enabled
        if self.use_char_features and char_ids is not None:
            char_features = self.char_cnn(char_ids)
            embeds = torch.cat([word_embeds, char_features], dim=-1)
        else:
            embeds = word_embeds

        embeds = self.dropout(embeds)

        # Pack sequence for LSTM (to handle variable lengths efficiently)
        lengths = mask.sum(dim=1).cpu()
        packed_embeds = nn.utils.rnn.pack_padded_sequence(
            embeds,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        # BiLSTM forward
        packed_output, _ = self.lstm(packed_embeds)

        # Unpack
        # Shape: (batch_size, seq_len, hidden_size * 2)
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True
        )

        lstm_output = self.dropout(lstm_output)

        # Project to tag space (emissions)
        # Shape: (batch_size, seq_len, num_tags)
        emissions = self.hidden2tag(lstm_output)

        return emissions

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor,
                char_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass (returns emissions).

        Args:
            token_ids: Token IDs, shape (batch_size, seq_len)
            mask: Mask for valid positions, shape (batch_size, seq_len)
            char_ids: Character IDs, shape (batch_size, seq_len, max_word_len)

        Returns:
            Emission scores, shape (batch_size, seq_len, num_tags)
        """
        return self._get_lstm_features(token_ids, mask, char_ids)

    def loss(self, token_ids: torch.Tensor, tags: torch.Tensor,
             mask: torch.Tensor, char_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute negative log-likelihood loss.

        Args:
            token_ids: Token IDs, shape (batch_size, seq_len)
            tags: True tags, shape (batch_size, seq_len)
            mask: Mask for valid positions, shape (batch_size, seq_len)
            char_ids: Character IDs, shape (batch_size, seq_len, max_word_len)

        Returns:
            Loss (scalar)
        """
        # Get emissions from BiLSTM
        emissions = self._get_lstm_features(token_ids, mask, char_ids)

        # Compute CRF loss
        loss = self.crf(emissions, tags, mask)

        return loss

    def predict(self, token_ids: torch.Tensor, mask: torch.Tensor,
                char_ids: Optional[torch.Tensor] = None) -> List[List[int]]:
        """
        Predict tag sequences using Viterbi decoding.

        Args:
            token_ids: Token IDs, shape (batch_size, seq_len)
            mask: Mask for valid positions, shape (batch_size, seq_len)
            char_ids: Character IDs, shape (batch_size, seq_len, max_word_len)

        Returns:
            List of predicted tag sequences
        """
        # Get emissions from BiLSTM
        emissions = self._get_lstm_features(token_ids, mask, char_ids)

        # Decode using Viterbi
        pred_tags = self.crf.decode(emissions, mask)

        return pred_tags

    def get_embeddings(self) -> torch.Tensor:
        """
        Get embedding weights.

        Returns:
            Embedding weight matrix
        """
        return self.embedding.weight.data
