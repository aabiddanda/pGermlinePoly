"""Sufficient-statistic E-step and int32 read counts.

Without clone-level annotations the EM never stores the (M, J) gamma matrix:
``_e_step_stats`` reduces it to per-site totals and per-(alt, ref) pair
weights. These tests pin that reduction to the full-matrix path, and check
that int32 and int64 read counts give identical results.
"""

import numpy as np
import pytest

import poly_utils as pu
from pGermlinePoly.pGermlinePoly import ProbGermline


def _sim_X(rng, M, J, depth):
    n = rng.poisson(depth, (M, J))
    a = rng.binomial(n, rng.choice([0.002, 0.5], size=(M, 1)))
    return np.stack([n - a, a], axis=-1)


@pytest.fixture(params=[3, 15, 400], ids=["depth3", "depth15", "depth400"])
def model_inputs(request):
    rng = np.random.default_rng(request.param)
    M, J = 300, 25
    X = _sim_X(rng, M, J, request.param)
    Theta = np.column_stack([np.ones(M), rng.normal(size=M)])
    return X, Theta, rng


def test_build_pair_index_covers_every_pair():
    X = np.array(
        [[[3, 2], [0, 0], [300, 5]], [[7, 0], [1, 1], [2, 70000]]], dtype=np.int32
    )
    dense, keys, pair_alt, pair_ref = pu.build_pair_index(X)
    got = set(zip(pair_alt.tolist(), pair_ref.tolist()))
    want = {(int(a), int(r)) for r, a in X.reshape(-1, 2)}
    assert got == want
    assert np.all(np.diff(keys.astype(np.float64)) > 0)
    # Dense entries point at the right slot.
    for a, r in [(2, 3), (0, 0), (1, 1), (0, 7)]:
        s = dense[r * 256 + a]
        assert (pair_alt[s], pair_ref[s]) == (a, r)


@pytest.mark.parametrize("het_conc,het_mode", [(np.inf, "site"), (50.0, "clone")])
def test_e_step_stats_matches_full_gammas(model_inputs, het_conc, het_mode):
    X, Theta, rng = model_inputs
    pg = ProbGermline(X, Theta, het_conc=het_conc, het_mode=het_mode)
    lam = np.array([-1.0, 0.4])
    kappa = 300.0
    eta0, gam = pg._e_step(lam, np.zeros(0), kappa)
    _, _, pair_alt, pair_ref = pair_index = pu.build_pair_index(pg.X)
    eta1, G, W = pg._e_step_stats(lam, kappa, pair_index)
    np.testing.assert_array_equal(eta0, eta1)
    np.testing.assert_allclose(G, gam.sum(axis=1), rtol=1e-12, atol=1e-300)
    for k in (0.3, 7.0, 1e3, 1e6):
        np.testing.assert_allclose(
            pu.kappa_score_pairs(pair_alt, pair_ref, W, pg.mu, k),
            pu.kappa_score(pg.X, gam, pg.mu, k, eta0),
            rtol=1e-11,
        )
        np.testing.assert_allclose(
            pu.kappa_Q_pairs(pair_alt, pair_ref, W, pg.mu, k),
            pu.kappa_Q(pg.X, gam, pg.mu, k, eta0),
            rtol=1e-11,
        )


def test_m_steps_accept_stats(model_inputs):
    X, Theta, _ = model_inputs
    pg = ProbGermline(X, Theta)
    lam = np.array([-1.0, 0.4])
    eta0, gam = pg._e_step(lam, np.zeros(0), 300.0)
    pair_index = pu.build_pair_index(pg.X)
    eta1, G, W = pg._e_step_stats(lam, 300.0, pair_index)
    l0, _ = pg.m_step_lambda_beta(eta0, gam, np.zeros(2), np.zeros(0))
    l1, _ = pg.m_step_lambda_beta(eta1, None, np.zeros(2), np.zeros(0), gamma_sums=G)
    np.testing.assert_allclose(l0, l1, rtol=1e-9, atol=1e-12)
    k0 = pg._m_step_kappa(gam, eta0, 100.0)
    k1 = pg._m_step_kappa(None, eta1, 100.0, pair_index=pair_index, pair_weights=W)
    # Brent's xtol/rtol is 1e-6, so agreement is only expected to that level.
    assert k1 == pytest.approx(k0, rel=1e-5)


def test_clone_annotations_reject_stats():
    rng = np.random.default_rng(0)
    M, J = 40, 5
    X = _sim_X(rng, M, J, 10)
    pg = ProbGermline(X, np.ones((M, 1)), Phi=rng.normal(size=(M, J, 1)))
    with pytest.raises(ValueError):
        pg.m_step_lambda_beta(
            np.zeros(M), None, np.zeros(1), np.zeros(1), gamma_sums=np.zeros(M)
        )
    with pytest.raises(ValueError):
        pg._e_step_stats(np.zeros(1), 100.0, pu.build_pair_index(pg.X))


def test_int32_counts_match_int64():
    rng = np.random.default_rng(7)
    M, J = 200, 12
    X = _sim_X(rng, M, J, 15)
    Theta = np.column_stack([np.ones(M), rng.normal(size=M)])
    fits = []
    for dt in (np.int64, np.int32):
        Xd = X.astype(dt)
        pg = ProbGermline(Xd, Theta.copy())
        assert pg.X.dtype == dt
        assert pg.X is Xd  # no copy: callers sharing X keep sharing it
        _, lam, _, kappa = pg.em_algo(max_iter=20)
        fits.append(
            (
                lam,
                kappa,
                pg.post_prob_poly(lambdas=lam, kappa=kappa),
                pg.loglik_ratio_het(),
            )
        )
    for a, b in zip(*fits):
        np.testing.assert_array_equal(a, b)


def test_validate_X_converts_other_dtypes():
    X = np.ones((3, 4, 2), dtype=np.int16)
    out = ProbGermline.validate_X(X)
    assert out.dtype == np.int64


def test_m_step_kappa_does_not_retain_gammas():
    """brentq keeps the score closure in a reference cycle; the (M, J)
    gammas it captured must still be freed when the M-step returns (they
    used to accumulate across EM iterations until a full GC)."""
    import gc
    import weakref

    rng = np.random.default_rng(0)
    M, J = 3000, 40
    n = rng.poisson(15, (M, J))
    a = rng.binomial(n, rng.choice([0.002, 0.5], size=(M, 1)))
    pg = ProbGermline(
        np.stack([n - a, a], -1), np.column_stack([np.ones(M), rng.normal(size=M)])
    )
    old = gc.get_threshold()
    gc.disable()
    try:
        lam = np.zeros(2)
        kappa = 100.0
        for _ in range(3):  # later iterations bracket an interior root -> brentq
            eta, gam = pg._e_step(lam, np.zeros(0), kappa)
            ref = weakref.ref(gam)
            lam, _ = pg.m_step_lambda_beta(eta, gam, lam, np.zeros(0))
            kappa = pg._m_step_kappa(gam, eta, kappa)
            del gam
            assert ref() is None
    finally:
        gc.enable()
        gc.set_threshold(*old)


def test_set_num_threads_round_trips():
    previous = pu.set_num_threads(2)
    try:
        assert pu.max_threads() == 2
        assert pu.set_num_threads(1) == 2
        assert pu.max_threads() == 1
    finally:
        pu.set_num_threads(previous)
    assert pu.max_threads() == previous


def test_set_num_threads_rejects_zero():
    with pytest.raises(ValueError):
        pu.set_num_threads(0)


def test_e_step_stats_same_for_any_thread_count(model_inputs):
    """The thread count is a speed setting only: results must not change."""
    X, Theta, _ = model_inputs
    pg = ProbGermline(X, Theta)
    lam = np.array([-1.0, 0.4])
    pair_index = pu.build_pair_index(pg.X)
    previous = pu.max_threads()
    try:
        out = {}
        for t in (1, 3):
            pu.set_num_threads(t)
            # A fresh work dict sizes the per-thread buffers from max_threads().
            work = {}
            out[t] = pg._e_step_stats(lam, 300.0, pair_index, work)
            assert work["W_thread"].shape[0] == t
    finally:
        pu.set_num_threads(previous)
    np.testing.assert_array_equal(out[1][0], out[3][0])
    np.testing.assert_array_equal(out[1][1], out[3][1])
    # Per-thread partial sums are added in a different grouping.
    np.testing.assert_allclose(out[1][2], out[3][2], rtol=1e-12)


def test_m_steps_need_gammas_or_stats():
    rng = np.random.default_rng(1)
    M, J = 30, 4
    pg = ProbGermline(_sim_X(rng, M, J, 10), np.ones((M, 1)))
    with pytest.raises(ValueError, match="gamma_sums"):
        pg.m_step_lambda_beta(np.zeros(M), None, np.zeros(1), np.zeros(0))
    with pytest.raises(ValueError, match="pair_weights"):
        pg._m_step_kappa(None, np.zeros(M), 100.0)
    with pytest.raises(ValueError, match="pair_index"):
        pg._m_step_kappa(None, np.zeros(M), 100.0, pair_weights=np.ones(3))
