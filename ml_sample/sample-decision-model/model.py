import torch
import torch.nn as nn


class DecisionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
    ) -> None:
        super().__init__()

        # Token Embedding
        self.embedding = nn.Embedding(
            vocab_size,
            hidden_dim
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Decision Scorer
        self.scorer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        mask_positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # [B, L] -> [B, L, D]
        x = self.embedding(input_ids)

        # [B, L, D] -> [B, L, D]
        hidden_states = self.encoder(x)

        # Extract [MASK] hidden states
        # [B, K, D]
        batch_indices = torch.arange(
            input_ids.size(0),
            device=input_ids.device
        ).unsqueeze(1)

        option_hidden = hidden_states[
            batch_indices,
            mask_positions
        ]

        # [B, K, D] -> [B, K, 1]
        logits = self.scorer(option_hidden)

        # [B, K]
        logits = logits.squeeze(-1)

        # [B, K]
        probabilities = torch.softmax(logits, dim=-1)

        return {
            "hidden_states": hidden_states,
            "option_hidden": option_hidden,
            "logits": logits,
            "probabilities": probabilities
        }
