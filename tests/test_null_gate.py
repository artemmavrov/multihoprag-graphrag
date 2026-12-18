import numpy as np

from graphrag_bench.null_gate import NullQueryGate, extract_gate_features


def test_null_gate_oof_separable() -> None:
    rng = np.random.default_rng(42)
    pos_non_null = rng.normal(loc=[3.0, 2.5, 2.0, 0.85, 1.5, 0.05], scale=0.3, size=(60, 6))
    neg_null = rng.normal(loc=[-3.0, -3.5, -3.5, 0.45, 0.2, 0.01], scale=0.3, size=(30, 6))
    features = np.vstack([pos_non_null, neg_null])
    is_null = np.array([0] * 60 + [1] * 30)
    tokens = np.full(90, 200.0)

    gate = NullQueryGate(min_non_null_retention=0.95)
    out = gate.fit_oof_and_select(features, is_null, tokens, n_splits=5, random_state=42)
    assert len(out["sweep"]) > 10
    abstain_null, _ = gate.predict_abstain(extract_gate_features([-3.2, -3.5], [0.4], [0.01]))
    abstain_valid, _ = gate.predict_abstain(extract_gate_features([3.2, 2.8], [0.85], [0.05]))
    assert abstain_null is True
    assert abstain_valid is False
