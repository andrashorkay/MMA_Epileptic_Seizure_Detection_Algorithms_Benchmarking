import copy
import os
from timeit import default_timer as timer

import numpy as np
import torch
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from tqdm import tqdm

from finetuning.finetune_evaluator import Evaluator


class Trainer(object):
    """Adapted CBraMod trainer supporting checkpoint-based training resumption."""

    def __init__(self, params, data_loader, model):
        self.params = params
        self.data_loader = data_loader

        # Separate evaluators for validation and final test performance
        self.val_eval = Evaluator(params, self.data_loader["val"])
        self.test_eval = Evaluator(params, self.data_loader["test"])

        self.model = model.cuda()

        # Select the loss function according to the downstream task
        if self.params.downstream_dataset in [
            "FACED",
            "SEED-V",
            "PhysioNet-MI",
            "ISRUC",
            "BCIC2020-3",
            "TUEV",
            "BCIC-IV-2a",
        ]:
            self.criterion = CrossEntropyLoss(
                label_smoothing=self.params.label_smoothing
            ).cuda()
        elif self.params.downstream_dataset in [
            "SHU-MI",
            "CHB-MIT",
            "Mumtaz2016",
            "MentalArithmetic",
            "TUAB",
        ]:
            # Binary cross-entropy operates directly on model logits
            self.criterion = BCEWithLogitsLoss().cuda()
        elif self.params.downstream_dataset == "SEED-VIG":
            self.criterion = MSELoss().cuda()

        self.best_model_states = None

        # Separate backbone parameters from other model parameters to
        # support different learning rates and optional backbone freezing
        backbone_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)

                if params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)

        if self.params.optimizer == "AdamW":
            if (
                self.params.multi_lr
            ):  # set different learning rates for different modules
                self.optimizer = torch.optim.AdamW(
                    [
                        {"params": backbone_params, "lr": self.params.lr},
                        {
                            "params": other_params,
                            # Original square-root batch-size scaling
                            "lr": 0.001 * (self.params.batch_size / 256) ** 0.5,
                        },
                    ],
                    weight_decay=self.params.weight_decay,
                )
            else:
                self.optimizer = torch.optim.AdamW(
                    self.model.parameters(),
                    lr=self.params.lr,
                    weight_decay=self.params.weight_decay,
                )
        else:
            if self.params.multi_lr:
                self.optimizer = torch.optim.SGD(
                    [
                        {"params": backbone_params, "lr": self.params.lr},
                        {"params": other_params, "lr": self.params.lr * 5},
                    ],
                    momentum=0.9,
                    weight_decay=self.params.weight_decay,
                )
            else:
                self.optimizer = torch.optim.SGD(
                    self.model.parameters(),
                    lr=self.params.lr,
                    momentum=0.9,
                    weight_decay=self.params.weight_decay,
                )

        # Cosine annealing is applied after each training batch,
        # with the schedule spanning the entire training duration
        self.data_length = len(self.data_loader["train"])
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.params.epochs * self.data_length, eta_min=1e-6
        )
        print(self.model)

    def train_for_multiclass(self):
        """Train a multiclass model and select the best validation kappa."""
        f1_best = 0
        kappa_best = 0
        acc_best = 0
        cm_best = None
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader["train"], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                # Arrange the class dimension as required by CrossEntropyLoss
                if self.params.downstream_dataset == "ISRUC":
                    loss = self.criterion(pred.transpose(1, 2), y)
                else:
                    loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.params.clip_value
                    )
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            # Evaluate validation performance after each epoch
            with torch.no_grad():
                acc, kappa, f1, cm = self.val_eval.get_metrics_for_multiclass(
                    self.model
                )
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        kappa,
                        f1,
                        optim_state["param_groups"][0]["lr"],
                        (timer() - start_time) / 60,
                    )
                )
                print(cm)
                # Select the model according to validation Cohen's kappa
                if kappa > kappa_best:
                    print("kappa increasing....saving weights !! ")
                    print(
                        "Val Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                            acc,
                            kappa,
                            f1,
                        )
                    )
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    kappa_best = kappa
                    f1_best = f1
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

        # Restore the selected model before evaluating the test partition
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, kappa, f1, cm = self.test_eval.get_metrics_for_multiclass(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, kappa: {:.5f}, f1: {:.5f}".format(
                    acc, kappa, f1
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = (
                self.params.model_dir
                + "/epoch{}_acc_{:.5f}_kappa_{:.5f}_f1_{:.5f}.pth".format(
                    best_f1_epoch, acc, kappa, f1
                )
            )
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_binaryclass(self):
        """
        Train a binary classification model with checkpoint-based resumption
        and model selection according to validation ROC-AUC.
        """
        acc_best = 0
        # Allow the first finite validation ROC-AUC to establish a checkpoint
        roc_auc_best = -float("inf")
        pr_auc_best = 0
        best_f1_epoch = 0
        cm_best = None

        # Resume training if a checkpoint already exists
        checkpoint_path = os.path.join(self.params.model_dir, "checkpoint_latest.pth")

        start_epoch = 0

        if os.path.isfile(checkpoint_path):
            checkpoint = torch.load(
                checkpoint_path, map_location="cuda", weights_only=False
            )

            # Restore the latest training weights, rather than the best weights
            self.model.load_state_dict(checkpoint["model_state_dict"])

            # Restore optimiser state, including accumulated momentum statistics
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Continue the learning-rate schedule from its previous position
            self.optimizer_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            # Recover the number of completed epochs and the previous best score
            start_epoch = int(checkpoint["epoch"])
            roc_auc_best = float(checkpoint["best_roc_auc"])
            best_f1_epoch = int(checkpoint["best_epoch"])

            self.best_model_states = checkpoint["best_model_state_dict"]

            print(f"Resuming training from epoch {start_epoch + 1}")

        for epoch in range(start_epoch, self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader["train"], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)

                # BCEWithLogitsLoss combines sigmoid and binary cross-entropy
                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())

                # Limit the gradient norm before updating model parameters
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.params.clip_value
                    )
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            # Evaluate validation performance without calculating gradients
            with torch.no_grad():
                acc, pr_auc, roc_auc, cm = self.val_eval.get_metrics_for_binaryclass(
                    self.model
                )
                print(
                    "Epoch {} : Training Loss: {:.5f}, acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        acc,
                        pr_auc,
                        roc_auc,
                        optim_state["param_groups"][0]["lr"],
                        (timer() - start_time) / 60,
                    )
                )
                print(cm)

                # Retain the original CBraMod model selection criterion:
                # the highest validation ROC-AUC
                if roc_auc > roc_auc_best:
                    print("roc_auc increasing....saving weights !! ")
                    print(
                        "Val Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                            acc, pr_auc, roc_auc
                        )
                    )
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    pr_auc_best = pr_auc
                    roc_auc_best = roc_auc
                    cm_best = cm

                    # Preserve the selected weights independently of
                    # subsequent training updates
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

                # Save the latest training state after every epoch
                os.makedirs(self.params.model_dir, exist_ok=True)

                # Store both the latest training state for resumption and
                # the best validation weights for final test evaluation
                checkpoint = {
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.optimizer_scheduler.state_dict(),
                    "best_roc_auc": roc_auc_best,
                    "best_epoch": best_f1_epoch,
                    "best_model_state_dict": self.best_model_states,
                }

                checkpoint_path = os.path.join(
                    self.params.model_dir, "checkpoint_latest.pth"
                )

                temporary_path = checkpoint_path + ".tmp"

                # Write to a temporary file before atomically replacing the
                # previous checkpoint to protect against job interruption
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, checkpoint_path)

                print(f"Checkpoint saved: {checkpoint_path}")

        # Evaluate the best validation checkpoint rather than the final epoch
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(
                self.model
            )
            print("***************************Test results************************")
            print(
                "Test Evaluation: acc: {:.5f}, pr_auc: {:.5f}, roc_auc: {:.5f}".format(
                    acc,
                    pr_auc,
                    roc_auc,
                )
            )
            print(cm)
            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)

            # Export the selected model weights separately from the resumable
            # training checkpoint, using the original naming convention
            model_path = (
                self.params.model_dir
                + "/epoch{}_acc_{:.5f}_pr_{:.5f}_roc_{:.5f}.pth".format(
                    best_f1_epoch, acc, pr_auc, roc_auc
                )
            )
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)

    def train_for_regression(self):
        """Train a regression model and select the best validation R-squared."""
        corrcoef_best = 0
        r2_best = 0
        rmse_best = 0
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []
            for x, y in tqdm(self.data_loader["train"], mininterval=10):
                self.optimizer.zero_grad()
                x = x.cuda()
                y = y.cuda()
                pred = self.model(x)
                loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.data.cpu().numpy())
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.params.clip_value
                    )
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), self.params.clip_value)
                self.optimizer.step()
                self.optimizer_scheduler.step()

            optim_state = self.optimizer.state_dict()

            # Calculate regression metrics on the validation partition
            with torch.no_grad():
                corrcoef, r2, rmse = self.val_eval.get_metrics_for_regression(
                    self.model
                )
                print(
                    "Epoch {} : Training Loss: {:.5f}, corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}, LR: {:.5f}, Time elapsed {:.2f} mins".format(
                        epoch + 1,
                        np.mean(losses),
                        corrcoef,
                        r2,
                        rmse,
                        optim_state["param_groups"][0]["lr"],
                        (timer() - start_time) / 60,
                    )
                )
                # Select the checkpoint using validation R-squared
                if r2 > r2_best:
                    print("r2 increasing....saving weights !! ")
                    print(
                        "Val Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                            corrcoef, r2, rmse
                        )
                    )
                    best_r2_epoch = epoch + 1
                    corrcoef_best = corrcoef
                    r2_best = r2
                    rmse_best = rmse
                    self.best_model_states = copy.deepcopy(self.model.state_dict())

        # Restore and evaluate the best validation checkpoint
        self.model.load_state_dict(self.best_model_states)
        with torch.no_grad():
            print("***************************Test************************")
            corrcoef, r2, rmse = self.test_eval.get_metrics_for_regression(self.model)
            print("***************************Test results************************")
            print(
                "Test Evaluation: corrcoef: {:.5f}, r2: {:.5f}, rmse: {:.5f}".format(
                    corrcoef, r2, rmse
                )
            )

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
            model_path = (
                self.params.model_dir
                + "/epoch{}_corrcoef_{:.5f}_r2_{:.5f}_rmse_{:.5f}.pth".format(
                    best_r2_epoch, corrcoef, r2, rmse
                )
            )
            torch.save(self.model.state_dict(), model_path)
            print("model save in " + model_path)
