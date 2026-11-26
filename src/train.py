"""End-to-end training script: load data, train our from-scratch logistic
regression, evaluate it, and sanity-check it against sklearn's
LogisticRegression on the same data.

Use --dataset to choose between the clean synthetic dataset (good for
verifying the math) and the real, messy Titanic dataset (a practical
test of the whole pipeline on real data).
"""
import argparse
import os

from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from src.data import load_data, load_titanic_data
from src.model import LogisticRegressionScratch
from src.metrics import (
    accuracy,
    confusion_matrix,
    precision_recall_f1,
    plot_loss_curve,
    plot_confusion_matrix,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def report(name, y_true, y_pred):
    acc = accuracy(y_true, y_pred)
    prf = precision_recall_f1(y_true, y_pred)
    print(f"\n-- {name} --")
    print(f"accuracy:  {acc:.4f}")
    print(f"precision: {prf['precision']:.4f}")
    print(f"recall:    {prf['recall']:.4f}")
    print(f"f1:        {prf['f1']:.4f}")
    return acc


def main(dataset="synthetic"):
    if dataset == "titanic":
        X_train, X_test, y_train, y_test, feature_names = load_titanic_data()
        confusion_labels = ("died", "survived")
    else:
        X_train, X_test, y_train, y_test, feature_names = load_data()
        confusion_labels = ("class 0", "class 1")

    print(f"Dataset: {dataset}  (train={X_train.shape}, test={X_test.shape})")

    # --- Our from-scratch model ---
    model = LogisticRegressionScratch(lr=0.1, n_iters=2000, verbose=True)
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    report("Scratch model - TRAIN", y_train, train_preds)
    scratch_test_acc = report("Scratch model - TEST", y_test, test_preds)

    cm = confusion_matrix(y_test, test_preds)
    print("\nTest confusion matrix [[TN, FP], [FN, TP]]:\n", cm)

    plot_loss_curve(
        model.loss_history,
        save_path=os.path.join(RESULTS_DIR, f"loss_curve_{dataset}.png"),
        title=f"Scratch Logistic Regression - Training Loss ({dataset})",
    )
    plot_confusion_matrix(
        cm,
        save_path=os.path.join(RESULTS_DIR, f"confusion_matrix_{dataset}.png"),
        labels=confusion_labels,
    )

    # --- sklearn baseline, same data, as a correctness sanity check ---
    sk_model = SklearnLogisticRegression(max_iter=2000)
    sk_model.fit(X_train, y_train)
    sk_test_preds = sk_model.predict(X_test)
    sklearn_test_acc = report("sklearn LogisticRegression - TEST", y_test, sk_test_preds)

    print(f"\nScratch test accuracy:  {scratch_test_acc:.4f}")
    print(f"sklearn test accuracy:  {sklearn_test_acc:.4f}")
    print(f"Difference:             {abs(scratch_test_acc - sklearn_test_acc):.4f}")
    print(f"\nPlots saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["synthetic", "titanic"], default="synthetic"
    )
    args = parser.parse_args()
    main(dataset=args.dataset)
