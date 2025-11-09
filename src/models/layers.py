"""
Neural network layers for NER models.

This module provides:
- CRF (Conditional Random Field) layer
- Character-level CNN (optional enhancement)
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class CRF(nn.Module):
    """
    Conditional Random Field layer for sequence labeling.

    This implements:
    - Forward algorithm for computing log partition function
    - Viterbi algorithm for finding best tag sequence
    - Negative log-likelihood loss computation

    Args:
        num_tags: Number of tags (including PAD tag)
        pad_idx: Index of PAD tag (transitions to/from PAD will be impossible)
    """

    def __init__(self, num_tags: int, pad_idx: int = 0):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.pad_idx = pad_idx

        # Transition parameters: transitions[i, j] = score of transitioning from tag i to tag j
        # Shape: (num_tags, num_tags)
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))

        # Initialize transitions
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize transition parameters."""
        # Start and end transitions
        nn.init.uniform_(self.transitions, -0.1, 0.1)

        # Impossible transitions to/from PAD
        self.transitions.data[self.pad_idx, :] = -10000.0
        self.transitions.data[:, self.pad_idx] = -10000.0

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Compute negative log-likelihood loss.

        Args:
            emissions: Emission scores from BiLSTM, shape (batch_size, seq_len, num_tags)
            tags: True tags, shape (batch_size, seq_len)
            mask: Mask for valid positions, shape (batch_size, seq_len)

        Returns:
            Negative log-likelihood loss (scalar)
        """
        # Compute log partition function (normalizer)
        log_partition = self._compute_log_partition(emissions, mask)

        # Compute score of true sequence
        gold_score = self._compute_score(emissions, tags, mask)

        # NLL = log_partition - gold_score
        # Average over batch
        nll = (log_partition - gold_score).mean()

        return nll

    def _compute_score(self, emissions: torch.Tensor, tags: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """
        Compute score of a given tag sequence.

        Args:
            emissions: Emission scores, shape (batch_size, seq_len, num_tags)
            tags: Tag sequence, shape (batch_size, seq_len)
            mask: Mask, shape (batch_size, seq_len)

        Returns:
            Sequence scores, shape (batch_size,)
        """
        batch_size, seq_len = tags.shape

        # Emission scores for the given tags
        # Shape: (batch_size, seq_len)
        emission_scores = emissions.gather(2, tags.unsqueeze(2)).squeeze(2)

        # Mask out padding positions
        emission_scores = emission_scores * mask.float()

        # Transition scores
        # For each position, get transition from previous tag to current tag
        # Shape: (batch_size, seq_len - 1)
        transition_scores = torch.zeros(batch_size, device=emissions.device)

        for i in range(1, seq_len):
            # Get transition score from tags[:, i-1] to tags[:, i]
            # Only add if both positions are valid (not padding)
            valid = mask[:, i] & mask[:, i - 1]

            if valid.any():
                # Get previous and current tags
                prev_tags = tags[:, i - 1]
                curr_tags = tags[:, i]

                # Get transition scores
                # transitions[prev_tag, curr_tag]
                trans = self.transitions[prev_tags, curr_tags]

                # Add transition scores where valid
                transition_scores = transition_scores + trans * valid.float()

        # Total score = sum of emission scores + sum of transition scores
        total_score = emission_scores.sum(dim=1) + transition_scores

        return total_score

    def _compute_log_partition(self, emissions: torch.Tensor,
                                mask: torch.Tensor) -> torch.Tensor:
        """
        Compute log partition function using forward algorithm.

        Args:
            emissions: Emission scores, shape (batch_size, seq_len, num_tags)
            mask: Mask, shape (batch_size, seq_len)

        Returns:
            Log partition function, shape (batch_size,)
        """
        batch_size, seq_len, num_tags = emissions.shape

        # Initialize forward variables
        # alpha[t] = log sum of scores of all paths ending at time t
        # Start with first position
        alpha = emissions[:, 0, :]  # Shape: (batch_size, num_tags)

        # Iterate through sequence
        for i in range(1, seq_len):
            # Get emission scores for current position
            emit_scores = emissions[:, i, :].unsqueeze(1)  # Shape: (batch_size, 1, num_tags)

            # Get transition scores: from all previous tags to all current tags
            # alpha[:, :, None] has shape (batch_size, num_tags, 1)
            # transitions[None, :, :] has shape (1, num_tags, num_tags)
            # Result shape: (batch_size, num_tags, num_tags)
            trans_scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)

            # Add emission scores
            # Shape: (batch_size, num_tags, num_tags)
            next_alpha = trans_scores + emit_scores

            # Log-sum-exp over previous tags (dim=1)
            # Shape: (batch_size, num_tags)
            next_alpha = torch.logsumexp(next_alpha, dim=1)

            # Update alpha, but only for valid positions
            # Where mask is 0, keep previous alpha
            alpha = torch.where(mask[:, i].unsqueeze(1), next_alpha, alpha)

        # Sum over all possible ending tags
        log_partition = torch.logsumexp(alpha, dim=1)

        return log_partition

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        """
        Find the best tag sequence using Viterbi algorithm.

        Args:
            emissions: Emission scores, shape (batch_size, seq_len, num_tags)
            mask: Mask, shape (batch_size, seq_len)

        Returns:
            List of best tag sequences (one per batch item)
        """
        batch_size, seq_len, num_tags = emissions.shape

        # Viterbi algorithm
        # viterbi[t, tag] = max score of sequences ending in tag at time t
        # backpointers[t, tag] = best previous tag for sequences ending in tag at time t

        # Initialize
        viterbi = emissions[:, 0, :]  # Shape: (batch_size, num_tags)
        backpointers = []

        # Forward pass
        for i in range(1, seq_len):
            # Previous viterbi scores
            # Shape: (batch_size, num_tags, 1)
            prev_viterbi = viterbi.unsqueeze(2)

            # Transition scores
            # Shape: (1, num_tags, num_tags)
            trans = self.transitions.unsqueeze(0)

            # Emission scores
            # Shape: (batch_size, 1, num_tags)
            emit = emissions[:, i, :].unsqueeze(1)

            # Compute scores for all paths
            # Shape: (batch_size, num_tags, num_tags)
            scores = prev_viterbi + trans + emit

            # Find best previous tag for each current tag
            # Shape: (batch_size, num_tags)
            next_viterbi, best_tags = scores.max(dim=1)

            # Update viterbi scores (only for valid positions)
            viterbi = torch.where(mask[:, i].unsqueeze(1), next_viterbi, viterbi)

            backpointers.append(best_tags)

        # Backtrack to find best path
        best_paths = []

        for batch_idx in range(batch_size):
            # Find actual sequence length for this sample
            seq_length = mask[batch_idx].sum().item()

            # Find best ending tag
            _, best_last_tag = viterbi[batch_idx].max(dim=0)
            best_path = [best_last_tag.item()]

            # Backtrack
            for i in range(len(backpointers) - 1, -1, -1):
                if i < seq_length - 1:
                    best_last_tag = backpointers[i][batch_idx, best_last_tag]
                    best_path.insert(0, best_last_tag.item())

            # Pad path to sequence length if needed
            best_path = best_path[:seq_length]

            best_paths.append(best_path)

        return best_paths


class CharCNN(nn.Module):
    """
    Character-level CNN for learning character-based word representations.

    Args:
        num_chars: Number of unique characters
        char_embedding_dim: Dimension of character embeddings
        char_hidden_size: Size of character-level features
        kernel_size: Kernel size for CNN
        padding_idx: Index for padding character
    """

    def __init__(self,
                 num_chars: int,
                 char_embedding_dim: int = 30,
                 char_hidden_size: int = 50,
                 kernel_size: int = 3,
                 padding_idx: int = 0):
        super(CharCNN, self).__init__()

        self.char_embedding = nn.Embedding(
            num_chars,
            char_embedding_dim,
            padding_idx=padding_idx
        )

        self.conv = nn.Conv1d(
            in_channels=char_embedding_dim,
            out_channels=char_hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )

        self.dropout = nn.Dropout(0.5)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            char_ids: Character IDs, shape (batch_size, seq_len, max_word_len)

        Returns:
            Character-level features, shape (batch_size, seq_len, char_hidden_size)
        """
        batch_size, seq_len, max_word_len = char_ids.shape

        # Reshape for character embedding
        # (batch_size * seq_len, max_word_len)
        char_ids_flat = char_ids.view(-1, max_word_len)

        # Character embeddings
        # (batch_size * seq_len, max_word_len, char_embedding_dim)
        char_embeds = self.char_embedding(char_ids_flat)

        # Transpose for conv1d: (batch_size * seq_len, char_embedding_dim, max_word_len)
        char_embeds = char_embeds.transpose(1, 2)

        # Apply convolution
        # (batch_size * seq_len, char_hidden_size, max_word_len)
        char_features = self.conv(char_embeds)

        # Max pooling over character dimension
        # (batch_size * seq_len, char_hidden_size)
        char_features = torch.max(char_features, dim=2)[0]

        # Reshape back
        # (batch_size, seq_len, char_hidden_size)
        char_features = char_features.view(batch_size, seq_len, -1)

        char_features = self.dropout(char_features)

        return char_features
