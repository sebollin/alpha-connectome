import numpy as np

from alfa_connectome.features import FeatureSpec, OnlineFeatureState, build_causal_features


def test_online_equals_vectorized():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 40, 5)).astype(np.float32)
    spec = FeatureSpec()
    F = build_causal_features(X, spec)
    assert F.shape == (3, 40, spec.width(5))
    for s in range(3):
        st = OnlineFeatureState(5, spec)
        for t in range(40):
            np.testing.assert_allclose(st.update(X[s, t]), F[s, t], rtol=1e-5, atol=1e-5)


def test_features_are_causal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1, 30, 3)).astype(np.float32)
    F1 = build_causal_features(X)
    X2 = X.copy()
    X2[:, 20:] += 5.0  # perturbar el futuro
    F2 = build_causal_features(X2)
    np.testing.assert_array_equal(F1[:, :20], F2[:, :20])
