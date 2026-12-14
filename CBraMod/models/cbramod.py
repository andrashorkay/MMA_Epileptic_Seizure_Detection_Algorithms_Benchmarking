import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the authors' custom Transformer implementation.
#
# TransformerEncoderLayer defines one encoder block.
# TransformerEncoder stacks multiple encoder blocks.
# The criss-cross attention mechanism is implemented in
# criss_cross_transformer.py, not in this file.
from models.criss_cross_transformer import (
    TransformerEncoderLayer,
    TransformerEncoder,
)


class CBraMod(nn.Module):
    """
    CBraMod EEG foundation model.

    The architecture consists of three main components:

        1. PatchEmbedding:
           Convert EEG patches into feature vectors using
           convolution, FFT and positional encoding.

        2. TransformerEncoder:
           Model spatial and temporal relationships between
           EEG patches using criss-cross attention.

        3. Output projection:
           Project the Transformer features into the output
           representation required by the task.

    Typical input:
        (batch_size, 16, 10, 200)

    Typical output:
        (batch_size, 16, 10, 200)

    The input and output have the same shape, but they do
    not necessarily represent the same type of information.
    """

    def __init__(
        self,
        in_dim=200,  # Number of EEG samples per input patch.
        out_dim=200,  # Passed to PatchEmbedding but not actually used inside its implementation.
        d_model=200,  # Embedding dimension expected by the Transformer.
        dim_feedforward=800,
        seq_len=30,
        n_layer=12,
        nhead=8,
    ):
        # Initialise the PyTorch module.
        super().__init__()

        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)

        # Construct the architecture of ONE encoder layer.
        encoder_layer = TransformerEncoderLayer(
            # Number of features in each patch embedding.
            d_model=d_model,
            # Number of attention heads.
            # The custom implementation divides these between
            # spatial and temporal attention.
            nhead=nhead,
            # Hidden dimension of the feedforward network.
            # With the default configuration: 200 -> 800 -> 200.
            dim_feedforward=dim_feedforward,
            # The batch dimension is the first dimension.
            batch_first=True,
            # Apply normalisation before the attention/FFN
            # operations (Pre-LayerNorm architecture).
            norm_first=True,
            # Gaussian Error Linear Unit activation.
            # A smooth nonlinear activation used in Transformers.
            activation=F.gelu,
        )

        # Stack n_layer encoder layers.
        # Each layer processes the patch representations and
        # updates them using spatial and temporal attention.
        self.encoder = TransformerEncoder(
            encoder_layer,
            num_layers=n_layer,
            enable_nested_tensor=False,
        )

        # Map the Transformer features to the required output dimension.
        self.proj_out = nn.Sequential(
            # nn.Linear(d_model, d_model*2),
            # nn.GELU(),
            # nn.Linear(d_model*2, d_model),
            # nn.GELU(),
            # (B, C, S, d_model) -> (B, C, S, out_dim)
            nn.Linear(d_model, out_dim),
        )

        # Pretrained weights, if provided, are loaded AFTER this initialisation by the calling code.
        self.apply(_weights_init)

    def forward(self, x, mask=None):
        """
        Execute the CBraMod forward pass.

        Args:
            x: EEG patches with shape (B, C, S, P).

                B = batch size
                C = number of EEG channels
                S = number of temporal patches per channel
                P = samples per patch (normally 200)

            mask: Optional tensor indicating which patches
                  should be masked during pretraining.

        Returns:
            out: Output tensor of shape (B, C, S, out_dim).
        """

        # Convert raw EEG patches into learned embeddings. The PatchEmbedding module combines:
        #   - CNN-based temporal features,
        #   - FFT-based spectral features,
        #   - convolutional positional encoding.
        # Input:  (B, 16, 10, 200)
        # Output: (B, 16, 10, 200)
        patch_emb = self.patch_embedding(x, mask)

        # Process embeddings through the Transformer.
        # Each encoder layer exchanges information between
        # patches across EEG channels and time.
        # Input:  (B, 16, 10, 200)
        # Output: (B, 16, 10, 200)
        feats = self.encoder(patch_emb)

        # Apply the final output projection.
        #
        # During pretraining, this produces values used
        # for the masked-patch reconstruction objective.
        #
        # During CHB-MIT fine-tuning, model_for_chb.py
        # replaces proj_out with nn.Identity(), allowing
        # the classifier to use Transformer features directly.
        out = self.proj_out(feats)

        return out


class PatchEmbedding(nn.Module):
    """
    Convert EEG signal patches into Transformer embeddings.

    Three sources of information are combined:

        1. Temporal features extracted by a CNN.
        2. Spectral features extracted using FFT.
        3. Spatial-temporal positional information.

    Input:
        (B, C, S, 200)

    Output:
        (B, C, S, d_model)

    The default d_model is 200.
    """

    def __init__(self, in_dim, out_dim, d_model, seq_len):
        super().__init__()

        # Save the Transformer embedding dimension.
        self.d_model = d_model

        # Note:
        # out_dim and seq_len are accepted as arguments
        # but are not used by this implementation.

        # Learn positional/contextual information through a
        # depthwise 2D convolution.
        #
        # Input shape for this convolution:
        #     (B, d_model, C, S)
        #
        # The two spatial dimensions represent:
        #     C = EEG channels
        #     S = temporal patches
        #
        # Kernel (19, 7):
        #     19 positions along the channel dimension.
        #      7 positions along the temporal dimension.
        #
        # Padding (9, 3) preserves these dimensions.
        #
        # groups=d_model creates a DEPTHWISE convolution:
        # each embedding feature is convolved separately.
        #
        # The convolution provides learned spatial-temporal
        # context without requiring a fixed number of patches.
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=(19, 7),
                stride=(1, 1),
                padding=(9, 3),
                groups=d_model,
            ),
        )

        # Define the replacement signal used for masked
        # EEG patches during self-supervised pretraining.
        # requires_grad=False means the mask vector is fixed:
        # it is not updated through gradient descent.
        self.mask_encoding = nn.Parameter(
            torch.zeros(in_dim),
            requires_grad=False,
        )

        # Alternative implementation considered by the authors:
        # a randomly initialised, trainable mask vector.
        # self.mask_encoding = nn.Parameter(
        #     torch.randn(in_dim),
        #     requires_grad=True
        # )

        # This network independently processes the waveform
        # of each EEG patch using temporal convolutions.
        #
        # It treats a patch as a one-dimensional time signal.
        # The Conv2d kernel has height 1, so the convolution
        # does not directly mix different EEG patches/channels.
        #
        # With a 200-sample patch:
        #
        # (B, 1, C*S, 200)
        #        |
        #        v
        # (B, 25, C*S, 8)
        #
        # The final 25 * 8 = 200 features are reshaped into
        # one embedding per EEG patch.
        self.proj_in = nn.Sequential(
            # First temporal convolution.
            #
            # 1 input feature map -> 25 feature maps.
            #
            # Kernel width 49 samples.
            # Stride 25 reduces the temporal dimension.
            #
            # With 200 input samples:
            # output width = floor((200+48-49)/25)+1 = 8.
            nn.Conv2d(
                in_channels=1,
                out_channels=25,
                kernel_size=(1, 49),
                stride=(1, 25),
                padding=(0, 24),
            ),
            # Group Normalisation:
            # divide the 25 feature maps into 5 groups.
            #
            # Unlike BatchNorm, GroupNorm does not rely
            # on running statistics across training batches.
            nn.GroupNorm(5, 25),
            # Introduce a nonlinear activation.
            nn.GELU(),
            # Second temporal convolution.
            #
            # Preserve 25 feature maps and temporal width 8.
            nn.Conv2d(
                in_channels=25,
                out_channels=25,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            # Third temporal convolution.
            #
            # Refine the extracted temporal features.
            # Shape remains (B, 25, C*S, 8).
            nn.Conv2d(
                in_channels=25,
                out_channels=25,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
            ),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        # A real-valued FFT of a 200-sample patch produces
        # 101 nonredundant frequency bins.
        #
        # This linear layer maps those 101 frequency
        # magnitudes into the 200-dimensional embedding
        # space used by the Transformer.
        self.spectral_proj = nn.Sequential(
            # (B, C, S, 101) -> (B, C, S, d_model)
            nn.Linear(101, d_model),
            # Randomly deactivate 10% of the projected
            # spectral features during training.
            nn.Dropout(0.1),
            # nn.LayerNorm(d_model, eps=1e-5),
        )

        # Alternative normalisation/projection layers
        # considered in the original source.
        # self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        # self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        # self.proj_in = nn.Sequential(
        #     nn.Linear(in_dim, d_model, bias=False),
        # )

    def forward(self, x, mask=None):
        """
        Generate patch embeddings for an EEG recording.

        Input:
            x.shape = (B, C, S, P)

        For CHB-MIT:
            C = 16 channels
            S = 10 patches per channel
            P = 200 samples per patch

        Output:
            (B, C, S, d_model)
        """

        # Read the dimensions of the input tensor.
        bz, ch_num, patch_num, patch_size = x.shape

        if mask == None:
            # No masking during ordinary downstream inference.
            # All EEG patches remain unchanged.
            mask_x = x

        else:
            # Copy the input to avoid changing x in place.
            mask_x = x.clone()

            # Replace selected patches with the mask vector.
            # mask == 1 identifies which patches are masked.
            # The mask vector contains zeros by default.
            # This is primarily used during self-supervised
            # pretraining, not seizure classification.
            mask_x[mask == 1] = self.mask_encoding

        # Combine the channel and patch dimensions.
        # Original: (B, C, S, P)
        # New:      (B, 1, C*S, P)
        # contiguous() makes the tensor memory layout suitable
        # for the subsequent view().
        mask_x = mask_x.contiguous().view(bz, 1, ch_num * patch_num, patch_size)

        # Pass every EEG patch through the CNN.
        # Input:  (B, 1, C*S, 200)
        # Output: (B, 25, C*S, 8)
        patch_emb = self.proj_in(mask_x)

        # Rearrange the CNN output into one embedding per patch.
        # permute changes dimension ordering:
        # (B, 25, C*S, 8) -> (B, C*S, 25, 8)
        # view then combines the last two dimensions:
        # 25 * 8 = 200
        # Final shape:
        # (B, C, S, 200)
        patch_emb = (
            patch_emb.permute(0, 2, 1, 3)
            .contiguous()
            .view(bz, ch_num, patch_num, self.d_model)
        )

        # Flatten all EEG patches into separate signal vectors.
        # (B, 1, C*S, 200) -> (B*C*S, 200)
        # This allows FFT to operate on each patch independently.
        mask_x = mask_x.contiguous().view(bz * ch_num * patch_num, patch_size)

        # Compute the one-dimensional real FFT.
        # dim=-1 means along the sample/time dimension.
        # norm="forward" divides the Fourier coefficients
        # by the number of samples.
        # Input:  (B*C*S, 200)
        # Output: (B*C*S, 101), complex-valued
        spectral = torch.fft.rfft(
            mask_x,
            dim=-1,
            norm="forward",
        )

        # Retain the magnitude of each Fourier coefficient.
        # This discards the phase information from this branch.
        # Reshape the result back into:
        # (B, C, S, 101)
        spectral = torch.abs(spectral).contiguous().view(bz, ch_num, patch_num, 101)

        # Project FFT magnitudes into the Transformer
        # embedding space.
        # (B, C, S, 101) -> (B, C, S, 200)
        spectral_emb = self.spectral_proj(spectral)

        # Elementwise addition of CNN and FFT features.
        #
        # Both have shape (B, C, S, 200).
        #
        # Each patch embedding now contains information
        # extracted from the raw waveform and its spectrum.
        #
        # This is ADDITION, not concatenation.
        patch_emb = patch_emb + spectral_emb

        # Conv2d expects:
        # (batch, feature_channels, height, width)
        # Rearrange:
        # (B, C, S, 200) -> (B, 200, C, S)
        # Apply the depthwise positional convolution.
        positional_embedding = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))

        # Return to the Transformer input format:
        # (B, 200, C, S) -> (B, C, S, 200)
        positional_embedding = positional_embedding.permute(0, 2, 3, 1)

        # Combine feature information and positional context.
        # Final embedding shape: (B, C, S, 200)
        patch_emb = patch_emb + positional_embedding

        # Return the representations to the Transformer.
        return patch_emb


def _weights_init(m):
    """
    Custom parameter initialisation function.

    Called by self.apply(_weights_init) during CBraMod
    construction.

    This function initialises selected layer types.
    """

    # Initialise linear-layer weights using Kaiming normal.
    #
    # The chosen initialisation assumes ReLU-like
    # activations, even though the model uses GELU.
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(
            m.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

    # Initialise Conv1d weights in the same way.
    #
    # Note: The PatchEmbedding module actually uses
    # Conv2d layers, which are not explicitly covered
    # by this condition. They retain their initialisation
    # from PyTorch unless another function changes it.
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(
            m.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

    # Initialise BatchNorm1d scale and bias parameters.
    # The current PatchEmbedding uses GroupNorm instead.
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


# This block is executed only when cbramod.py is run
# directly. It is not executed when imported elsewhere.
if __name__ == "__main__":
    # Select GPU if available; otherwise select CPU.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Construct the original CBraMod foundation model.
    model = CBraMod(
        in_dim=200,
        out_dim=200,
        d_model=200,
        dim_feedforward=800,
        seq_len=30,
        n_layer=12,
        nhead=8,
    ).to(device)

    # Load the publicly available pretrained weights.
    #
    # These were obtained through self-supervised
    # pretraining on TUEG.
    model.load_state_dict(
        torch.load(
            "pretrained_weights/pretrained_weights.pth",
            map_location=device,
        )
    )

    # Generate synthetic EEG:
    #
    # 8 recordings
    # 16 EEG channels
    # 10 temporal patches
    # 200 samples per patch
    #
    # Note: The original code unconditionally calls .cuda().
    # It will therefore fail on a CPU-only machine,
    # despite the device selection above.
    a = torch.randn((8, 16, 10, 200)).cuda()

    # Pass the synthetic EEG through the foundation model.
    b = model(a)

    # Display input and output dimensions.
    # Expected:
    # (8, 16, 10, 200) (8, 16, 10, 200)
    print(a.shape, b.shape)
