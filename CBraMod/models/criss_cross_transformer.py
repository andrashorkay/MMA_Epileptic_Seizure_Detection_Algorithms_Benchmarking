import copy

# Optional and Union describe type hints; Callable describes a function
# that can be passed as the activation. Any is imported but unused here.
from typing import Optional, Any, Union, Callable

import torch
import torch.nn as nn

# The original file contains an unused commented-out import:
# import torch.nn.functional as F
import warnings  # Imported in the original code but not used.
from torch import Tensor  # Type hint for tensors passed into methods.
from torch.nn import functional as F  # Provides F.relu and F.gelu.


class TransformerEncoder(nn.Module):
    """Stack identical-in-structure, independently trainable encoder layers.

    Called by CBraMod with num_layers=12. For input (B, C, S, D),
    the encoder returns an updated tensor with the same shape.
    """

    def __init__(
        self,
        encoder_layer,
        num_layers,
        norm=None,
        enable_nested_tensor=True,
        mask_check=True,
    ):
        super().__init__()

        # Internal PyTorch instrumentation: records that this module was used.
        # It does not perform any neural-network calculation.
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")

        # deepcopy produces num_layers separate modules with their OWN weights.
        # The values start as copies of encoder_layer, then train independently.
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

        # Optional normalisation applied after the entire encoder stack.
        # CBraMod leaves norm=None, so no final normalisation is performed.
        self.norm = norm

        # NOTE: enable_nested_tensor and mask_check are accepted but UNUSED.
        # This wrapper is simpler than PyTorch's built-in TransformerEncoder.

    def forward(
        self,
        src: Tensor,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: Optional[bool] = None,
    ) -> Tensor:
        # Initial input shape: (B, C, S, D),
        output = src

        # Apply encoder layers one after another. Each preserves shape.
        for mod in self.layers:
            output = mod(output, src_mask=mask)

        # Optionally apply final normalisation (not used in CBraMod default).
        if self.norm is not None:
            output = self.norm(output)

        # IMPORTANT: This function ignores src_key_padding_mask and is_causal.
        # Only 'mask' is passed to the individual encoder layers.
        return output


class TransformerEncoderLayer(nn.Module):
    """One criss-cross Transformer encoder block.

    It consists of two residual sublayers:
        1) split-feature spatial and temporal self-attention;
        2) position-wise feedforward network.

    Input/output: (B, C, S, D), where
        B = batch size,
        C = number of EEG channels (16 for CHB-MIT),
        S = number of 1-second patches (10 for a 10-second window),
        D = learned feature dimension (200), NOT 200 raw EEG samples.
    """

    __constants__ = ["norm_first"]  # Helps PyTorch's TorchScript machinery.

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        # Forward these options to all newly created PyTorch layers.
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        # Spatial self-attention:
        # - operates across CHANNELS within each fixed time patch;
        # - receives D/2 embedding features, using nhead/2 attention heads.
        # With D=200 and nhead=8: embed_dim=100 and 4 heads (25 dims/head).
        self.self_attn_s = nn.MultiheadAttention(
            d_model // 2,
            nhead // 2,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            **factory_kwargs,
        )

        # Temporal self-attention:
        # - operates across TIME PATCHES within each fixed EEG channel;
        # - has separate learned Q/K/V projections from the spatial branch.
        self.self_attn_t = nn.MultiheadAttention(
            d_model // 2,
            nhead // 2,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            **factory_kwargs,
        )

        # Position-wise feedforward network (the SAME MLP is applied
        # independently at every electrode/time-patch location).
        # CBraMod defaults: 200 -> 800 -> 200.
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        # Store configuration and construct the two LayerNorm layers.
        # Note: forward() below ALWAYS uses pre-normalisation,
        # regardless of the value stored in self.norm_first.
        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)  # After the attention block.
        self.dropout2 = nn.Dropout(dropout)  # After the feedforward block.

        # Convert the optional string 'relu' or 'gelu' to an actual function.
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        # Store an activation identifier for TorchScript compatibility.
        # This does NOT perform an activation; it just records its type.
        if activation is F.relu or isinstance(activation, torch.nn.ReLU):
            self.activation_relu_or_gelu = 1
        elif activation is F.gelu or isinstance(activation, torch.nn.GELU):
            self.activation_relu_or_gelu = 2
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation

    def __setstate__(self, state):
        """Restore a pickled module; support older checkpoints without activation."""
        super().__setstate__(state)
        if not hasattr(self, "activation"):
            self.activation = F.relu

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        # Shape stays (B, C, S, D) throughout this entire encoder layer.
        x = src

        # PRE-NORM + SPATIAL/TEMPORAL ATTENTION + RESIDUAL CONNECTION.
        # LayerNorm acts over the final D features at each (B,C,S) position.
        # The residual addition retains the original representation while
        # incorporating attention-based updates (important for deep networks).
        x = x + self._sa_block(
            self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
        )

        # PRE-NORM + FEEDFORWARD NETWORK + SECOND RESIDUAL CONNECTION.
        x = x + self._ff_block(self.norm2(x))
        return x

    # Self-attention block: the distinctive 'criss-cross' operation.
    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        # Here patch_size is the EMBEDDING dimension D=200,
        # not the number of time samples in an EEG patch.
        bz, ch_num, patch_num, patch_size = x.shape

        # Divide each 200-dimensional embedding into two 100-dimensional
        # vectors. The first half attends across electrodes; the second
        # attends across time patches.
        # xs, xt: (B, C, S, D/2) = (B, 16, 10, 100).
        xs = x[:, :, :, : patch_size // 2]
        xt = x[:, :, :, patch_size // 2 :]

        # SPATIAL: collect all channels from the SAME time patch into one
        # attention sequence. Treat the B*S combinations as independent batches.
        # (B, C, S, 100) -> (B, S, C, 100) -> (B*S, C, 100).
        # Tokens attended to: C EEG channels (16 in CHB-MIT).
        xs = (
            xs.transpose(1, 2)
            .contiguous()
            .view(bz * patch_num, ch_num, patch_size // 2)
        )

        # TEMPORAL: collect all time patches of the SAME channel into one
        # attention sequence. Treat B*C combinations as independent batches.
        # (B, C, S, 100) -> (B*C, S, 100).
        # Tokens attended to: S time patches (10 in CHB-MIT).
        xt = xt.contiguous().view(bz * ch_num, patch_num, patch_size // 2)

        # Q=K=V=xs: spatial SELF-attention. Each channel can mix information
        # from other channels at the same temporal patch.
        # MultiheadAttention returns (output, attention_weights); [0] selects
        # the attention output. need_weights=False avoids returning the matrix.
        xs = self.self_attn_s(
            xs,
            xs,
            xs,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]

        # Restore the original channel/time order:
        # (B*S, C, 100) -> (B, S, C, 100) -> (B, C, S, 100).
        xs = (
            xs.contiguous().view(bz, patch_num, ch_num, patch_size // 2).transpose(1, 2)
        )

        # Q=K=V=xt: temporal SELF-attention. Each patch can mix information
        # from other time patches of the same channel.
        xt = self.self_attn_t(
            xt,
            xt,
            xt,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]

        # Restore (B, C, S, 100).
        xt = xt.contiguous().view(bz, ch_num, patch_num, patch_size // 2)

        # Recombine spatial and temporal feature halves, NOT add them.
        # (B,C,S,100) + (B,C,S,100) via concatenation -> (B,C,S,200).
        x = torch.concat((xs, xt), dim=3)

        # Randomly drop some values during training (identity at eval time).
        # NOTE: is_causal was accepted but is NOT passed to either MHA call.
        # If a common attn_mask is supplied to both branches, it must be
        # compatible with BOTH attention sequence lengths C and S.
        return self.dropout1(x)

    # Feedforward block: independently transforms each patch representation.
    def _ff_block(self, x: Tensor) -> Tensor:
        # Apply Linear(D->FFN), activation, dropout, Linear(FFN->D).
        # No operation here mixes electrodes or time patches with each other.
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """Translate an activation name to its PyTorch implementation."""
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    # Fail explicitly if another activation name was requested.
    raise RuntimeError(f"activation should be relu/gelu, not {activation}")


def _get_clones(module, N):
    # The original file includes this FIXME, although deepcopy works on
    # regular nn.Module objects in this use case.
    # FIXME: copy.deepcopy() is not defined on nn.module

    # Copy the *structure and initial weights* N times. Each copy gets
    # distinct Parameter objects and trains separately; weights are not shared.
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_seq_len(src: Tensor, batch_first: bool) -> Optional[int]:
    """Utility for ordinary 2D/3D attention inputs; unused in this forward path."""
    if src.is_nested:
        return None  # A nested tensor may not have one fixed sequence length.
    else:
        src_size = src.size()
        if len(src_size) == 2:
            # Unbatched attention: (S, E), so sequence length is dimension 0.
            return src_size[0]
        else:
            # Batched: (B, S, E) if batch_first, otherwise (S, B, E).
            seq_len_pos = 1 if batch_first else 0
            return src_size[seq_len_pos]


def _detect_is_causal_mask(
    mask: Optional[Tensor],
    is_causal: Optional[bool] = None,
    size: Optional[int] = None,
) -> bool:
    """Return whether the given attention mask is causal.

    Warning:
    If ``is_causal`` is not ``None``, its value will be returned as is. If a
    user supplies an incorrect ``is_causal`` hint,
    ``is_causal=False`` when the mask is in fact a causal attention.mask
       may lead to reduced performance relative to what would be achievable
       with ``is_causal=True``;
    ``is_causal=True`` when the mask is in fact not a causal attention.mask
       may lead to incorrect and unpredictable execution - in some scenarios,
       a causal mask may be applied based on the hint, in other execution
       scenarios the specified mask may be used. The choice may not appear
       to be deterministic, in that a number of factors like alignment,
       hardware SKU, etc influence the decision whether to use a mask or
       rely on the hint.
    ``size`` if not None, check whether the mask is a causal mask of the provided size
       Otherwise, checks for any causal mask.
    """
    # This helper is present in the original code but is NOT called by
    # TransformerEncoder.forward or TransformerEncoderLayer.forward.

    make_causal = is_causal is True
    if is_causal is None and mask is not None:
        sz = size if size is not None else mask.size(-2)
        causal_comparison = _generate_square_subsequent_mask(
            sz, device=mask.device, dtype=mask.dtype
        )

        # Compare against the standard upper-triangular causal mask.
        # Only masks of exactly matching shape are accepted in this code.
        if mask.size() == causal_comparison.size():
            make_causal = bool((mask == causal_comparison).all())
        else:
            make_causal = False
    return make_causal


def _generate_square_subsequent_mask(
    sz: int,
    device: torch.device = torch.device(
        torch._C._get_default_device()
    ),  # torch.device('cpu'),
    dtype: torch.dtype = torch.get_default_dtype(),
) -> Tensor:
    r"""Generate a square causal mask for the sequence. The masked positions are filled with float('-inf').

    Unmasked positions are filled with float(0.0).
    """
    # A causal mask prevents attending to FUTURE sequence positions.
    # torch.triu(..., diagonal=1) keeps -inf above the main diagonal
    # and replaces all other entries with 0.
    # This helper is not used by the default CBraMod forward pass.
    return torch.triu(
        torch.full((sz, sz), float("-inf"), dtype=dtype, device=device),
        diagonal=1,
    )


if __name__ == "__main__":
    # Standalone demo: only runs when executing this file directly.
    # This demo uses D=256, 19 channels and 30 time patches for testing;
    # it is not the 16-channel, D=200 CHB-MIT fine-tuning configuration.
    encoder_layer = TransformerEncoderLayer(
        d_model=256,
        nhead=4,
        dim_feedforward=1024,
        batch_first=True,
        norm_first=True,
        activation=F.gelu,
    )
    encoder = TransformerEncoder(
        encoder_layer, num_layers=2, enable_nested_tensor=False
    )

    # Original demo assumes CUDA and fails on a CPU-only machine.
    encoder = encoder.cuda()
    a = torch.randn((4, 19, 30, 256)).cuda()

    # Output shape is unchanged: (4, 19, 30, 256).
    b = encoder(a)
    print(a.shape, b.shape)
