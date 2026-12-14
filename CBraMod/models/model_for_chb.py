import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

# this is the pretrained EEG foundation model
from .cbramod import CBraMod


class Model(nn.Module):
    """
    CBraMod adapted for binary EEG seizure classification.

    Expected input shape:
        (batch_size, 16, 10, 200)

        16  = bipolar EEG channels
        10  = number of 1-second patches per channel
        200 = samples in each patch (200 Hz)

    Output shape:
        (batch_size,)

    Each output is a single logit indicating seizure activity.
    """

    def __init__(self, param):
        """
        Initialise the complete seizure-classification model.

        param contains the experiment configuration, including:
            use_pretrained_weights: whether to load foundation weights
            foundation_dir: path to pretrained checkpoint
            cuda: GPU index
            classifier: classifier architecture to use
            dropout: dropout probability
        """

        # Initialise PyTorch's nn.Module parent class
        super(Model, self).__init__()

        # constructs the CBraMod model
        self.backbone = CBraMod(
            in_dim=200,  # samples in one EEG patch
            out_dim=200,  # output projection dimension
            d_model=200,  # transformer embedding dimension
            dim_feedforward=800,  # Hidden dimension of Transformer FFNs
            seq_len=30,  # Sequence length configuration
            n_layer=12,  # Number of transformer layers
            nhead=8,  # total attention heads
        )

        # if enabled, use pretrained weights for the CBraMod backbone
        if param.use_pretrained_weights:
            # select and load onto GPU device
            map_location = torch.device(f"cuda:{param.cuda}")
            self.backbone.load_state_dict(
                torch.load(param.foundation_dir, map_location=map_location)
            )

        # Replace the original output projection with Identity. In the pretrained model,
        # proj_out maps Transformer features to the output used for signal reconstruction.
        # nn.Identity() returns its input unchanged, allowing the seizure classifier to
        # use the Transformer features directly instead of reconstructed EEG values.
        self.backbone.proj_out = nn.Identity()

        # The backbone produces features with shape: (batch_size, 16, 10, 200)
        # b = batch size
        # c = EEG channels (16)
        # s = temporal patches (10)
        # d = feature dimension (200)
        # four classifiers possible, only one is used at a time
        if param.classifier == "avgpooling_patch_reps":
            # Classifier A: Global average pooling
            # Average the features across all channels and
            # temporal patches, producing 200 features per
            # EEG window, then apply a linear classifier.
            self.classifier = nn.Sequential(
                # rearrange to (batch, features, channels, patches)
                Rearrange("b c s d -> b d c s"),
                # apply pytorch adaptive average pooling to reduce to (b, 200, 16, 10) -> (b, 200, 1, 1)
                nn.AdaptiveAvgPool2d((1, 1)),
                # (b, 200, 1, 1) -> (b, 200)
                nn.Flatten(),
                # linear classifier to produce a single logit (b, 200) -> (b,1)
                nn.Linear(200, 1),
                # rearrange to (b,) for BCEWithLogitsLoss
                Rearrange("b 1 -> (b 1)"),
            )

        # Classifier B: Single fully connected layer.
        # Keep all spatial and temporal patch features instead of averaging them.
        elif param.classifier == "all_patch_reps_onelayer":
            self.classifier = nn.Sequential(
                # (b, 16, 10, 200) -> (b, 32000)
                Rearrange("b c s d -> b (c s d)"),
                # linear classifier to produce a single logit
                nn.Linear(16 * 10 * 200, 1),
                # rearrange to (batch,) for BCEWithLogitsLoss
                Rearrange("b 1 -> (b 1)"),
            )

        # Classifier C: Two fully connected layers.
        # Compress 32000 patch features to a 200-dimensional
        # representation before predicting seizure activity.
        elif param.classifier == "all_patch_reps_twolayer":
            self.classifier = nn.Sequential(
                # (b, 16, 10, 200) -> (b, 32000)
                Rearrange("b c s d -> b (c s d)"),
                # (b, 32000) -> (b, 200)
                nn.Linear(16 * 10 * 200, 200),
                # Exponential Linear Unit activation. Introduces nonlinearity into the classifier.
                nn.ELU(),
                # Randomly zero some activations during training
                # to reduce overfitting.
                nn.Dropout(param.dropout),
                # (b, 200) -> (b, 1)
                nn.Linear(200, 1),
                # (b, 1) -> (b,) for BCEWithLogitsLoss
                Rearrange("b 1 -> (b 1)"),
            )
        # Classifier D: Three fully connected layers.
        # Uses all patch representations and progressively
        # reduces the number of features:
        # 32000 -> 2000 -> 200 -> 1
        elif param.classifier == "all_patch_reps":
            self.classifier = nn.Sequential(
                # (b, 16, 10, 200) -> (b, 32000)
                Rearrange("b c s d -> b (c s d)"),
                # (b, 32000) -> (b, 2000) (fullly connected layer)
                nn.Linear(16 * 10 * 200, 10 * 200),
                # Nonlinearity
                nn.ELU(),
                # Regularisation during training.
                nn.Dropout(param.dropout),
                # (b, 2000) -> (b, 200) (fully connected layer)
                nn.Linear(10 * 200, 200),
                nn.ELU(),
                nn.Dropout(param.dropout),
                # Final binary classification layer:
                # (b, 200) -> (b, 1)
                nn.Linear(200, 1),
                # (b, 1) -> (b,) for BCEWithLogitsLoss
                Rearrange("b 1 -> (b 1)"),
            )

    def forward(self, x):
        """
        Run one forward pass through the seizure detector.

        Args:
            x: EEG tensor of shape (b, 16, 10, 200).

        Returns:
            out: seizure logits with shape (b,).
        """
        bz, ch_num, seq_len, patch_size = x.shape
        # Run the input through the CBraMod backbone to extract features.
        feats = self.backbone(x)

        # Apply the selected seizure-classification head.
        out = self.classifier(feats)
        return out
