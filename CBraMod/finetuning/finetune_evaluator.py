import numpy as np
import torch
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)
from tqdm import tqdm


class Evaluator:
    """Evaluate downstream model performance on a given dataset partition."""

    def __init__(self, params, data_loader):
        self.params = params
        self.data_loader = data_loader

    def get_metrics_for_multiclass(self, model):
        """Calculate multiclass classification metrics."""
        model.eval()

        truths = []
        preds = []
        for x, y in tqdm(self.data_loader, mininterval=1):
            x = x.cuda()
            y = y.cuda()

            pred = model(x)

            # Select the class with the highest predicted logit
            pred_y = torch.max(pred, dim=-1)[1]

            truths += y.cpu().squeeze().numpy().tolist()
            preds += pred_y.cpu().squeeze().numpy().tolist()

        # Calculate metrics across all evaluated samples
        truths = np.array(truths)
        preds = np.array(preds)
        acc = balanced_accuracy_score(truths, preds)
        f1 = f1_score(truths, preds, average="weighted")
        kappa = cohen_kappa_score(truths, preds)
        cm = confusion_matrix(truths, preds)
        return acc, kappa, f1, cm

    def get_metrics_for_binaryclass(self, model):
        """Calculate window-level binary classification metrics."""
        model.eval()

        truths = []
        preds = []
        scores = []
        for x, y in tqdm(self.data_loader, mininterval=1):
            x = x.cuda()
            y = y.cuda()
            pred = model(x)

            # Convert model logits into probabilities and apply the
            # original classification threshold of 0.5
            score_y = torch.sigmoid(pred)
            pred_y = torch.gt(score_y, 0.5).long()

            # Flatten outputs to preserve a one-dimensional sequence,
            # including when the final batch contains only one sample
            truths += y.long().cpu().reshape(-1).numpy().tolist()
            preds += pred_y.cpu().reshape(-1).numpy().tolist()
            scores += score_y.cpu().reshape(-1).numpy().tolist()

        truths = np.array(truths)
        preds = np.array(preds)
        scores = np.array(scores)

        # Balanced accuracy gives equal weight to the recall of both classes
        acc = balanced_accuracy_score(truths, preds)

        # Calculate threshold-independent metrics using unthresholded
        # probabilities rather than binary predictions
        roc_auc = roc_auc_score(truths, scores)
        precision, recall, thresholds = precision_recall_curve(
            truths, scores, pos_label=1
        )

        # Calculate PR-AUC through trapezoidal integration
        pr_auc = auc(recall, precision)

        # Confusion matrix corresponding to the fixed classification threshold
        cm = confusion_matrix(truths, preds)
        return acc, pr_auc, roc_auc, cm

    def get_metrics_for_regression(self, model):
        """Calculate correlation, coefficient of determination and RMSE."""
        model.eval()

        truths = []
        preds = []
        for x, y in tqdm(self.data_loader, mininterval=1):
            x = x.cuda()
            y = y.cuda()
            pred = model(x)
            truths += y.cpu().squeeze().numpy().tolist()
            preds += pred.cpu().squeeze().numpy().tolist()

        truths = np.array(truths)
        preds = np.array(preds)

        # Calculate regression metrics across all evaluated samples
        corrcoef = np.corrcoef(truths, preds)[0, 1]
        r2 = r2_score(truths, preds)
        rmse = mean_squared_error(truths, preds) ** 0.5
        return corrcoef, r2, rmse
