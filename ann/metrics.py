"""
ann/metrics.py
==============
Metrik evaluasi model: akurasi, confusion matrix, precision/recall.
Semua implementasi murni NumPy — tanpa sklearn.
"""

import numpy as np


def accuracy(y_pred_proba: np.ndarray, y_true: np.ndarray) -> float:
    """
    Hitung akurasi klasifikasi.

    Parameters
    ----------
    y_pred_proba : np.ndarray  shape (N, K)  — output softmax (probabilitas)
    y_true       : np.ndarray  shape (N,)    — label integer ground truth

    Returns
    -------
    float  — akurasi dalam range [0.0, 1.0]
    """
    y_pred_class = np.argmax(y_pred_proba, axis=1)   # kelas prediksi
    return float(np.mean(y_pred_class == y_true))


def confusion_matrix_np(
    y_pred_proba: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """
    Buat confusion matrix (n_classes × n_classes).

    Baris  = kelas sebenarnya (true label)
    Kolom  = kelas prediksi   (predicted label)

    Diagonal utama = prediksi benar (True Positive per kelas).

    Parameters
    ----------
    y_pred_proba : np.ndarray  shape (N, K)
    y_true       : np.ndarray  shape (N,)   — integer labels
    n_classes    : int

    Returns
    -------
    np.ndarray  shape (n_classes, n_classes)  dtype int
    """
    y_pred = np.argmax(y_pred_proba, axis=1)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true.astype(int), y_pred.astype(int)):
        cm[true_label, pred_label] += 1
    return cm


def per_class_metrics(
    cm: np.ndarray,
    class_names: list[str] | None = None,
) -> list[dict]:
    """
    Hitung precision, recall, dan F1-score per kelas dari confusion matrix.

    Definisi:
        Precision_k = TP_k / (TP_k + FP_k)
        Recall_k    = TP_k / (TP_k + FN_k)
        F1_k        = 2 · Precision_k · Recall_k / (Precision_k + Recall_k)

    Parameters
    ----------
    cm           : np.ndarray  shape (K, K)
    class_names  : list[str] | None  — jika None, gunakan indeks numerik

    Returns
    -------
    list[dict]  — [{class, precision, recall, f1, support}, ...]
    """
    K      = cm.shape[0]
    names  = class_names if class_names else [str(i) for i in range(K)]
    result = []

    for k in range(K):
        TP = int(cm[k, k])
        FP = int(cm[:, k].sum()) - TP      # kolom k selain diagonal
        FN = int(cm[k, :].sum()) - TP      # baris k selain diagonal

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        support   = int(cm[k, :].sum())

        result.append({
            "class"    : names[k],
            "precision": round(precision, 4),
            "recall"   : round(recall,    4),
            "f1"       : round(f1,        4),
            "support"  : support,
        })

    return result
