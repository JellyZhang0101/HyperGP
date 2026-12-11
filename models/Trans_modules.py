"""Neural components for modality encoding and fusion. Encoders accept (batch, features) tensors and return (batch, embedding) representations. PredictionLevelMoEFusion combines scalar expert outputs; older embedding-level fusion classes remain for compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityEncoder(nn.Module):
    """Generic tabular modality encoder: Linear -> activation -> LayerNorm -> Dropout.
    
    Map tabular features to a compact embedding using Linear, GELU, dropout and normalization layers.
    """
    def __init__(self, in_dim, embed_dim=128, hidden=256, dropout=0.2):
        """Implementation notes
        --------------------
        Initialize ModalityEncoder, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        hidden: Hidden-layer width used by the configured neural block.
        dropout: Training dropout probability; module evaluation mode disables standard dropout.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x):
        """Implementation notes
        --------------------
        Apply the layers defined by ModalityEncoder to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        return self.net(x)


class FeatureDropoutMLPEncoder(nn.Module):
    """MLP encoder with input-level feature dropout.
    
    This is useful for metabolomics because metabolite features can be noisy, sparse,
    and highly sensitive to batch effects/outliers. Feature dropout encourages the
    model to avoid depending on a very small number of unstable metabolites.
    
    Regularize metabolic input values before mapping them into the shared embedding space.
    """
    def __init__(self, in_dim, embed_dim=128, hidden=256, dropout=0.2, feature_dropout=0.05):
        """Implementation notes
        --------------------
        Initialize FeatureDropoutMLPEncoder, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        hidden: Hidden-layer width used by the configured neural block.
        dropout: Training dropout probability; module evaluation mode disables standard dropout.
        feature_dropout: Probability of masking individual input feature values during training.
        """
        super().__init__()
        self.feature_dropout = nn.Dropout(feature_dropout)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x):
        """Implementation notes
        --------------------
        Apply the layers defined by FeatureDropoutMLPEncoder to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        x = self.feature_dropout(x)
        return self.net(x)


class SpectralCNNEncoder(nn.Module):
    """1D CNN encoder for hyperspectral features.
    
    The input is a flat vector (B, F), but hyperspectral columns are treated as an
    ordered 1D signal after load_spectral/preprocessing has sorted features using
    available metadata. This captures local smooth spectral patterns better than a
    plain MLP.
    
    Provide the optional convolutional spectral encoder; this alternative is selected explicitly through encoder_types.
    """
    def __init__(self, in_dim, embed_dim=128, channels=64, dropout=0.2, kernel_size=7):
        """Implementation notes
        --------------------
        Initialize SpectralCNNEncoder, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        dropout: Training dropout probability; module evaluation mode disables standard dropout.
        """
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.BatchNorm1d(channels),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.BatchNorm1d(channels),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(channels, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x):
        """Implementation notes
        --------------------
        Apply the layers defined by SpectralCNNEncoder to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        x = x.unsqueeze(1)  # (B, 1, F)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.proj(x)


class ModalityAttentionFusion(nn.Module):
    """Modality attention fusion module.
    
    Retain the legacy embedding-level attention fusion implementation; it is not the prediction-level MoE selected by train.py.
    """
    def __init__(self, embed_dim, att_hidden=None):
        """Implementation notes
        --------------------
        Initialize ModalityAttentionFusion, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        """
        super().__init__()
        if att_hidden is None:
            att_hidden = max(embed_dim // 2, 32)
        self.att_mlp = nn.Sequential(
            nn.Linear(embed_dim, att_hidden),
            nn.ReLU(),
            nn.Linear(att_hidden, 1),
        )

    def forward(self, feats):
        """Implementation notes
        --------------------
        Apply the layers defined by ModalityAttentionFusion to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        feats: Ordered list of modality representations, each shaped (batch, embedding).
        """
        m = torch.stack(feats, dim=1)       # (B, M, D)
        logits = self.att_mlp(m).squeeze(-1)
        weights = F.softmax(logits, dim=1)  # (B, M)
        fused = (m * weights.unsqueeze(-1)).sum(dim=1)
        return fused, weights


class ModalityGating(nn.Module):
    """Scalar gate per modality.
    
    Retain independent sigmoid gates for the older embedding-level fusion path; these gates are not the competitive Softmax MoE weights.
    """
    def __init__(self, embed_dim, gate_hidden=64):
        """Implementation notes
        --------------------
        Initialize ModalityGating, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        """
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )

    def forward(self, feats):
        """Implementation notes
        --------------------
        Apply the layers defined by ModalityGating to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        feats: Ordered list of modality representations, each shaped (batch, embedding).
        """
        m = torch.stack(feats, dim=1)
        logits = self.gate_mlp(m).squeeze(-1)
        gates = torch.sigmoid(logits)
        return gates



class PredictionLevelMoEFusion(nn.Module):
    """Prediction-level Mixture-of-Experts (MoE) fusion.
    
    Each modality token is passed to its own expert prediction head. A competitive
    softmax gate then directly combines the modality-specific predictions. This
    makes the learned modality weights part of the final prediction path rather
    than only an embedding-level visualization.
    
    Maintain one scalar regression head per modality and a joint competitive gate over expert predictions.
    """
    def __init__(
        self,
        embed_dim,
        modality_order,
        hidden=128,
        dropout=0.1,
        temperature=0.7,
    ):
        """Implementation notes
        --------------------
        Initialize PredictionLevelMoEFusion, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        modality_order: Ordered modality labels linking embeddings, experts and gate columns.
        hidden: Hidden-layer width used by the configured neural block.
        dropout: Training dropout probability; module evaluation mode disables standard dropout.
        temperature: Positive divisor applied to gate logits before Softmax; smaller values sharpen weights.
        """
        super().__init__()
        self.modality_order = list(modality_order)
        self.num_modalities = len(self.modality_order)
        if self.num_modalities < 1:
            raise ValueError("PredictionLevelMoEFusion requires at least one modality.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.temperature = float(temperature)

        self.experts = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(embed_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, 1),
            )
            for modality in self.modality_order
        })

        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * self.num_modalities, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, self.num_modalities),
        )

    def forward(self, feats):
        """Args:
            feats: list of modality embeddings, each with shape (B, D).
        
        Returns:
            final_pred: Tensor, shape (B, 1)
            gate_weights: Tensor, shape (B, M)
            expert_preds: Tensor, shape (B, M)
            gate_logits: Tensor, shape (B, M)
        
        Implementation notes
        --------------------
        Run one scalar regressor per modality and combine outputs using temperature-scaled Softmax weights from concatenated embeddings. Single-modality input uses a unit weight. Return fused predictions, weights, expert predictions and logits.
        
        Parameter notes
        ---------------
        feats: Ordered list of modality representations, each shaped (batch, embedding).
        """
        if len(feats) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modality features, got {len(feats)}."
            )

        if self.num_modalities == 1:
            # Keep a well-defined gate for single-modality experiments.
            expert_pred = self.experts[self.modality_order[0]](feats[0]).squeeze(-1)
            gate_weights = torch.ones(expert_pred.size(0), 1, device=expert_pred.device, dtype=expert_pred.dtype)
            gate_logits = torch.zeros_like(gate_weights)
            final_pred = expert_pred.unsqueeze(1)
            return final_pred, gate_weights, expert_pred.unsqueeze(1), gate_logits

        # The gate sees all contextualized embeddings, while each expert predicts
        # from its own branch. Thus weights belong to prediction pathways.
        gate_input = torch.cat(feats, dim=1)
        gate_logits = self.gate_net(gate_input)
        gate_weights = torch.softmax(gate_logits / self.temperature, dim=1)

        expert_preds = []
        for modality, feat in zip(self.modality_order, feats):
            expert_preds.append(self.experts[modality](feat).squeeze(-1))
        expert_preds = torch.stack(expert_preds, dim=1)  # (B, M)

        # Fuse scalar predictions rather than averaging latent embeddings.
        # Retaining the last dimension gives a regression output shaped (B, 1).
        final_pred = (gate_weights * expert_preds).sum(dim=1, keepdim=True)
        return final_pred, gate_weights, expert_preds, gate_logits
