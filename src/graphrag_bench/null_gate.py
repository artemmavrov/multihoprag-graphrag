import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def extract_gate_features(
    rerank_scores: list[float],
    dense_scores: list[float],
    graph_scores: list[float] | None = None,
) -> list[float]:
    r1 = float(rerank_scores[0]) if len(rerank_scores) > 0 else -15.0
    r2 = float(rerank_scores[1]) if len(rerank_scores) > 1 else r1
    r3_mean = float(np.mean(rerank_scores[:3])) if rerank_scores else -15.0
    d1 = float(dense_scores[0]) if dense_scores else 0.0
    gap = float(r1 - rerank_scores[min(4, len(rerank_scores) - 1)]) if rerank_scores else 0.0
    g1 = float(graph_scores[0]) if graph_scores else 0.0
    return [r1, r2, r3_mean, d1, gap, g1]


class NullQueryGate:
    def __init__(self, threshold: float = 0.5, min_non_null_retention: float = 0.94) -> None:
        self.threshold = threshold
        self.min_non_null_retention = min_non_null_retention
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)

    def fit_oof_and_select(
        self,
        features: np.ndarray,
        is_null: np.ndarray,
        token_counts: np.ndarray,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> dict:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        oof_probs = np.zeros(len(is_null), dtype=np.float64)

        for train_idx, val_idx in skf.split(features, is_null):
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(features[train_idx])
            x_va = scaler.transform(features[val_idx])
            clf = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            )
            clf.fit(x_tr, is_null[train_idx])
            oof_probs[val_idx] = clf.predict_proba(x_va)[:, 1]

        x_full = self.scaler.fit_transform(features)
        self.clf.fit(x_full, is_null)

        sweep: list[dict] = []
        best_thr = 0.5
        best_score = -1.0
        n_null = max(1, int(np.sum(is_null == 1)))
        n_non_null = max(1, int(np.sum(is_null == 0)))

        for thr in np.linspace(0.20, 0.92, 37):
            pred_null = oof_probs >= thr
            tp = int(np.sum(pred_null & (is_null == 1)))
            fp = int(np.sum(pred_null & (is_null == 0)))
            fn = int(np.sum((~pred_null) & (is_null == 1)))
            tn = int(np.sum((~pred_null) & (is_null == 0)))

            null_rej = tp / n_null
            non_null_ret = tn / n_non_null
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            avg_tok = float(np.mean(np.where(pred_null, 0.0, token_counts)))

            sweep.append(
                {
                    "threshold": float(round(float(thr), 4)),
                    "null_rejection_rate": float(null_rej),
                    "non_null_retention_rate": float(non_null_ret),
                    "precision": float(prec),
                    "f1": float(f1),
                    "avg_tokens": avg_tok,
                }
            )
            if non_null_ret >= self.min_non_null_retention and f1 > best_score:
                best_score = f1
                best_thr = float(thr)

        if best_score < 0:
            best_row = max(sweep, key=lambda r: r["f1"])
            best_thr = best_row["threshold"]

        self.threshold = best_thr
        oof_abstain = oof_probs >= best_thr
        return {
            "best_threshold": float(best_thr),
            "oof_probs": oof_probs,
            "oof_abstain": oof_abstain,
            "sweep": sweep,
        }

    def predict_abstain(self, feature_vec: list[float]) -> tuple[bool, float]:
        x = self.scaler.transform(np.asarray([feature_vec], dtype=np.float64))
        prob = float(self.clf.predict_proba(x)[0, 1])
        return prob >= self.threshold, prob
