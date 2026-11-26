"""
Evaluation metrics and plotting utilities for a binary classifier (labels 0/1).

Standalone module: implements everything from scratch using NumPy (no sklearn
metrics). Does NOT import from src/model.py or src/data.py.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correct predictions: (TP + TN) / total."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Returns a 2x2 int array [[TN, FP], [FN, TP]] for binary labels 0/1."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    return np.array([[tn, fp], [fn, tp]], dtype=int)


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Returns {'precision': float, 'recall': float, 'f1': float}.
    Division-by-zero cases return 0.0 instead of raising/NaN."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    # precision = TP / (TP + FP): of predicted positives, how many are correct
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    # recall = TP / (TP + FN): of actual positives, how many were found
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # f1 = harmonic mean of precision & recall
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def plot_loss_curve(loss_history: list, save_path: str | None = None, title: str = "Training Loss"):
    """Line plot of loss vs iteration. If save_path is given, save the figure
    there (create parent dirs if needed) and close the figure; otherwise show it."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(loss_history)), loss_history, color="tab:blue")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
    else:
        plt.show()


def plot_confusion_matrix(cm: np.ndarray, save_path: str | None = None,
                           labels=("malignant", "benign")):
    """Heatmap-style plot of a 2x2 confusion matrix with counts annotated in
    each cell and axis tick labels from `labels`. If save_path is given, save
    the figure there (create parent dirs if needed) and close the figure;
    otherwise show it."""
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    # annotate counts, choosing text color for contrast against the cell shade
    max_val = cm.max() if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > max_val / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    # --- Smoke test ---
    # y_true = [1,0,1,1,0,0,1,0]
    # y_pred = [1,0,0,1,0,1,1,0]
    # index:     0 1 2 3 4 5 6 7
    # Compare pairwise:
    #  i0: true1 pred1 -> TP
    #  i1: true0 pred0 -> TN
    #  i2: true1 pred0 -> FN
    #  i3: true1 pred1 -> TP
    #  i4: true0 pred0 -> TN
    #  i5: true0 pred1 -> FP
    #  i6: true1 pred1 -> TP
    #  i7: true0 pred0 -> TN
    # Counts: TP=3, TN=3, FN=1, FP=1 -> correct = 6/8 = 0.75 accuracy
    # confusion matrix [[TN, FP], [FN, TP]] = [[3, 1], [1, 3]]
    # precision = TP/(TP+FP) = 3/4 = 0.75
    # recall    = TP/(TP+FN) = 3/4 = 0.75
    # f1 = 2*0.75*0.75/(0.75+0.75) = 0.75

    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])

    acc = accuracy(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    prf = precision_recall_f1(y_true, y_pred)

    print("Accuracy:", acc)
    print("Confusion matrix:\n", cm)
    print("Precision/Recall/F1:", prf)

    assert abs(acc - 0.75) < 1e-9, f"Expected accuracy 0.75, got {acc}"
    assert np.array_equal(cm, np.array([[3, 1], [1, 3]])), f"Expected [[3,1],[1,3]], got {cm}"
    assert abs(prf["precision"] - 0.75) < 1e-9, f"Expected precision 0.75, got {prf['precision']}"
    assert abs(prf["recall"] - 0.75) < 1e-9, f"Expected recall 0.75, got {prf['recall']}"
    assert abs(prf["f1"] - 0.75) < 1e-9, f"Expected f1 0.75, got {prf['f1']}"

    print("All assertions passed!")

    # fake decreasing loss history for the loss-curve plot
    fake_loss = [1.0, 0.8, 0.6, 0.5, 0.4, 0.33, 0.28, 0.24, 0.21, 0.19]

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loss_path = os.path.join(project_root, "results", "smoke_test_loss.png")
    cm_path = os.path.join(project_root, "results", "smoke_test_confusion.png")

    plot_loss_curve(fake_loss, save_path=loss_path, title="Smoke Test Loss")
    plot_confusion_matrix(cm, save_path=cm_path)

    print(f"Saved loss curve to: {loss_path}")
    print(f"Saved confusion matrix to: {cm_path}")
