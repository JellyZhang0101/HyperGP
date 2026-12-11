"""HyperGP model combining modality-specific encoders, optional attention over modality tokens and prediction-level expert fusion. The class default permits a spectral CNN, but train.py explicitly selects an MLP spectral encoder. Modality order must match preprocessing concatenation order.
"""

import torch
import torch.nn as nn
from models.Trans_modules import (
    ModalityEncoder,
    FeatureDropoutMLPEncoder,
    SpectralCNNEncoder,
    PredictionLevelMoEFusion,
)


class TransformerModel(nn.Module):
    """Multi-modal phenotype prediction model with prediction-level MoE fusion.
    
    Main path:
      1. Modality-specific encoders
         SNP        -> MLP token
         Metabolome -> Feature-dropout MLP token
         Spectrum   -> configurable MLP/CNN token (train.py selects MLP)
      2. Optional Transformer encoder for cross-modality token interaction
      3. Prediction-level MoE fusion
         each modality token -> one expert prediction
         softmax gate -> final weighted prediction
    
    Compared with the older attention x sigmoid-gate embedding fusion, the gate
    now directly controls the final prediction and is therefore a real decision
    mechanism rather than only an embedding-averaging weight.
    
    Maintain independent encoders, optional modality-token attention and prediction-level MoE in one PyTorch module.
    """

    def __init__(
        self,
        input_dims,
        embed_dim=128,
        encoder_heads=4,
        encoder_layers=2,
        encoder_dropout=0.1,
        encoder_ff=4,
        modality_dropout_p=0.1,
        use_transformer=True,
        encoder_types=None,
        fusion_type="prediction_moe",
        moe_hidden=128,
        moe_dropout=0.1,
        moe_temperature=0.7,
    ):
        """Implementation notes
        --------------------
        Initialize TransformerModel, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        input_dims: Mapping from modality name to its retained feature count.
        embed_dim: Shared embedding width produced by each encoder and consumed by attention/fusion.
        """
        super().__init__()

        self.input_dims = {name: int(dim) for name, dim in input_dims.items() if int(dim) > 0}
        if len(self.input_dims) == 0:
            raise ValueError("TransformerModel requires at least one valid modality with dim > 0.")

        # Dictionary insertion order defines the concatenated input contract.
        # The loader and every inference caller must use this same block order.
        self.modality_order = list(self.input_dims.keys())
        self.num_modalities = len(self.modality_order)
        self.embed_dim = embed_dim
        self.modality_dropout_p = modality_dropout_p
        self.use_transformer = use_transformer
        self.fusion_type = fusion_type

        if encoder_types is None:
            encoder_types = {
                "snp": "mlp",
                "metab": "feature_dropout_mlp",
                "spectral": "spectral_cnn",
            }
        self.encoder_types = dict(encoder_types)

        self.encoders = nn.ModuleDict()
        for name, dim in self.input_dims.items():
            encoder_type = self.encoder_types.get(name, "mlp")
            hidden = max(embed_dim * 2, 128)
            if encoder_type == "spectral_cnn":
                self.encoders[name] = SpectralCNNEncoder(
                    in_dim=dim,
                    embed_dim=embed_dim,
                    channels=max(embed_dim // 2, 32),
                    dropout=0.2,
                    kernel_size=7,
                )
            elif encoder_type == "feature_dropout_mlp":
                self.encoders[name] = FeatureDropoutMLPEncoder(
                    in_dim=dim,
                    embed_dim=embed_dim,
                    hidden=hidden,
                    dropout=0.2,
                    feature_dropout=0.05,
                )
            else:
                self.encoders[name] = ModalityEncoder(
                    in_dim=dim,
                    embed_dim=embed_dim,
                    hidden=hidden,
                    dropout=0.2,
                )

        # Attention tokens represent whole modalities, not individual SNPs or
        # wavelengths. A single modality bypasses cross-modal attention.
        if use_transformer and self.num_modalities > 1:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=encoder_heads,
                dim_feedforward=encoder_ff * embed_dim,
                dropout=encoder_dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=encoder_layers,
                norm=nn.LayerNorm(embed_dim),
            )
        else:
            self.transformer = None

        if fusion_type != "prediction_moe":
            raise ValueError(
                "This upgraded TransformerModel currently supports fusion_type='prediction_moe' only."
            )

        self.moe_fusion = PredictionLevelMoEFusion(
            embed_dim=embed_dim,
            modality_order=self.modality_order,
            hidden=moe_hidden,
            dropout=moe_dropout,
            temperature=moe_temperature,
        )

        self.init_weights()

    def init_weights(self):
        """Implementation notes
        --------------------
        Initialize Linear weights with Xavier uniform values and biases with zero; initialize LayerNorm scale/offset to one/zero. Other layer types retain their own initialization.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0.0)
                nn.init.constant_(module.weight, 1.0)

    def apply_modality_dropout(self, feats):
        """Implementation notes
        --------------------
        During multi-modality training, mask an entire sample-level embedding independently for each modality. Restore one randomly chosen modality when all are masked. Do not rescale retained embeddings; evaluation and single-modality inputs bypass masking.
        
        Parameter notes
        ---------------
        feats: Ordered list of modality representations, each shaped (batch, embedding).
        """
        if not self.training or self.modality_dropout_p <= 0 or len(feats) <= 1:
            return feats

        keep_prob = 1.0 - self.modality_dropout_p
        batch_size = feats[0].size(0)
        num_modalities = len(feats)
        device = feats[0].device

        # Each mask entry applies to one entire embedding for one sample.
        # This differs from elementwise feature dropout inside the encoders.
        mask = (torch.rand(batch_size, num_modalities, device=device) < keep_prob).float()
        dropped_all = mask.sum(dim=1) == 0
        if dropped_all.any():
            random_keep = torch.randint(0, num_modalities, (int(dropped_all.sum().item()),), device=device)
            mask[dropped_all] = 0.0
            mask[dropped_all, random_keep] = 1.0

        return [feat * mask[:, i].unsqueeze(-1) for i, feat in enumerate(feats)]

    def encode_modalities(self, x):
        """Implementation notes
        --------------------
        Slice the concatenated sample-by-feature tensor using input_dims and insertion-ordered modality names, then apply the corresponding encoder. Return one batch-by-embedding tensor per modality.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        feats = []
        start = 0
        for name in self.modality_order:
            dim = self.input_dims[name]
            modality_x = x[:, start:start + dim]
            start += dim
            feats.append(self.encoders[name](modality_x))
        return feats

    def forward(self, x, return_weights=False):
        """Implementation notes
        --------------------
        Encode the concatenated inputs, apply training-only modality dropout, update modality tokens through the optional Transformer, and combine expert predictions. Return (batch, 1) predictions, optionally paired with gate/expert diagnostics. No positional encoding is added.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        return_weights: Whether to return prediction-path diagnostics together with phenotype predictions.
        """
        feats = self.encode_modalities(x)
        feats = self.apply_modality_dropout(feats)

        if self.transformer is not None:
            # (B, M, D): batch, modality-token count and shared embedding width.
            # No positional embedding or one-to-one raw-feature alignment is added.
            tokens = torch.stack(feats, dim=1)
            tokens = self.transformer(tokens)
            feats = [tokens[:, i, :] for i in range(tokens.size(1))]

        out, gate_weights, expert_preds, gate_logits = self.moe_fusion(feats)

        if return_weights:
            # Keep the old key names for compatibility with plotting scripts.
            # In v3 all three are the same competitive MoE gate because this is
            # the true final fusion weight.
            entropy = -(gate_weights * torch.log(gate_weights + 1e-8)).sum(dim=1)
            max_weight, max_index = gate_weights.max(dim=1)
            weight_info = {
                "modalities": list(self.modality_order),
                "attention_weights": gate_weights,
                "gate_values": gate_weights,
                "combined_weights": gate_weights,
                "expert_predictions": expert_preds,
                "gate_logits": gate_logits,
                "gate_entropy": entropy,
                "max_weight": max_weight,
                "max_modality_index": max_index,
                "encoder_types": dict(self.encoder_types),
                "fusion_type": self.fusion_type,
            }
            return out, weight_info

        return out
