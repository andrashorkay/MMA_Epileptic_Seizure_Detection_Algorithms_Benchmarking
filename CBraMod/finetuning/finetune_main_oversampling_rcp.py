import argparse
import random

import numpy as np
import torch

from datasets import (
    bciciv2a_dataset,
    chb_dataset_oversampling,
    faced_dataset,
    isruc_dataset,
    mumtaz_dataset,
    physio_dataset,
    seedv_dataset,
    seedvig_dataset,
    shu_dataset,
    speech_dataset,
    stress_dataset,
    tuab_dataset,
    tuev_dataset,
)
from finetuning.finetune_trainer_rcp import Trainer
from models import (
    model_for_bciciv2a,
    model_for_chb,
    model_for_faced,
    model_for_isruc,
    model_for_mumtaz,
    model_for_physio,
    model_for_seedv,
    model_for_seedvig,
    model_for_shu,
    model_for_speech,
    model_for_stress,
    model_for_tuab,
    model_for_tuev,
)


def main():
    """Fine-tune CBraMod using weighted oversampling for CHB-MIT training."""
    parser = argparse.ArgumentParser(
        description="CBraMod fine-tuning for downstream EEG tasks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # General training hyperparameters
    parser.add_argument("--seed", type=int, default=3407, help="random seed")
    parser.add_argument("--cuda", type=int, default=1, help="cuda number")
    parser.add_argument("--epochs", type=int, default=50, help="number of epochs")
    parser.add_argument(
        "--batch_size", type=int, default=64, help="batch size for training"
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-2, help="weight decay")
    parser.add_argument(
        "--optimizer", type=str, default="AdamW", help="optimizer (AdamW, SGD)"
    )
    parser.add_argument("--clip_value", type=float, default=1, help="clip_value")
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
    parser.add_argument(
        "--classifier",
        type=str,
        default="all_patch_reps",
        help="[all_patch_reps, all_patch_reps_twolayer, "
        "all_patch_reps_onelayer, avgpooling_patch_reps]",
    )
    # all_patch_reps: use all patch features with a three-layer classifier;
    # all_patch_reps_twolayer: use all patch features with a two-layer classifier;
    # all_patch_reps_onelayer: use all patch features with a one-layer classifier;
    # avgpooling_patch_reps: use average pooling for patch features;

    """############ Downstream dataset settings ############"""
    parser.add_argument(
        "--downstream_dataset",
        type=str,
        default="MentalArithmetic",
        help="[FACED, SEED-V, PhysioNet-MI, SHU-MI, ISRUC, CHB-MIT, BCIC2020-3, Mumtaz2016, "
        "SEED-VIG, MentalArithmetic, TUEV, TUAB, BCIC-IV-2a]",
    )
    # Require explicit dataset and output paths to avoid machine-specific defaults
    parser.add_argument(
        "--datasets_dir",
        type=str,
        required=True,
        help="Directory containing the preprocessed train, val and test datasets.",
    )
    parser.add_argument(
        "--num_of_classes", type=int, default=2, help="number of classes"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Output directory for model checkpoints and training results.",
    )
    # Additional data loading and fine-tuning settings
    parser.add_argument("--num_workers", type=int, default=16, help="num_workers")
    parser.add_argument(
        "--label_smoothing", type=float, default=0.1, help="label_smoothing"
    )
    # Support explicit activation and deactivation of boolean options
    # through command-line arguments
    parser.add_argument(
        "--multi_lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use different learning rates for different model modules.",
    )
    parser.add_argument(
        "--frozen",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the pretrained backbone during fine-tuning.",
    )
    parser.add_argument(
        "--use_pretrained_weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialise the model using pretrained CBraMod weights.",
    )
    parser.add_argument(
        "--foundation_dir",
        type=str,
        default="pretrained_weights/pretrained_weights.pth",
        help="foundation_dir",
    )

    # Target proportion of seizure windows drawn during weighted sampling.
    # The default of 0.05 corresponds to an expected positive fraction of 5%,
    # rather than an exact proportion within every training batch.
    parser.add_argument(
        "--positive_fraction",
        type=float,
        default=0.05,
        help="Target positive sampling fraction for CHB-MIT training",
    )

    params = parser.parse_args()
    print(params)

    # Initialise random seeds and select the requested GPU
    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    print("The downstream dataset is {}".format(params.downstream_dataset))

    # Select the dataset-specific loader, model and training procedure
    if params.downstream_dataset == "FACED":
        load_dataset = faced_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_faced.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "SEED-V":
        load_dataset = seedv_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_seedv.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "PhysioNet-MI":
        load_dataset = physio_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_physio.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "SHU-MI":
        load_dataset = shu_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_shu.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()
    elif params.downstream_dataset == "ISRUC":
        load_dataset = isruc_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_isruc.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "CHB-MIT":
        # Weighted oversampling experiment (Run 02).
        # Increase the sampling probability of seizure windows during training
        # while preserving the original dataset and validation/test distributions.
        load_dataset = chb_dataset_oversampling.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        # Retain the same model architecture and trainer as the adapted baseline
        model = model_for_chb.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()
    elif params.downstream_dataset == "BCIC2020-3":
        load_dataset = speech_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_speech.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "Mumtaz2016":
        load_dataset = mumtaz_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_mumtaz.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()
    elif params.downstream_dataset == "SEED-VIG":
        load_dataset = seedvig_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_seedvig.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_regression()
    elif params.downstream_dataset == "MentalArithmetic":
        load_dataset = stress_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_stress.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()
    elif params.downstream_dataset == "TUEV":
        load_dataset = tuev_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_tuev.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    elif params.downstream_dataset == "TUAB":
        load_dataset = tuab_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_tuab.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_binaryclass()
    elif params.downstream_dataset == "BCIC-IV-2a":
        load_dataset = bciciv2a_dataset.LoadDataset(params)
        data_loader = load_dataset.get_data_loader()
        model = model_for_bciciv2a.Model(params)
        t = Trainer(params, data_loader, model)
        t.train_for_multiclass()
    print("Done!!!!!")


def setup_seed(seed):
    """Set random seeds to improve experimental reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Prefer deterministic cuDNN algorithms where available
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    main()
