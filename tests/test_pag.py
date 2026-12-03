import numpy as np
import pytest
import scipy.sparse as sp

from pag import robust_depth, run_pag

KEYS = ["T", "p", "df", "psi", "r2", "r_proj", "slope", "dir_corr", "frac_lin", "frac_nonlin", "frac_context"]
DECOMP = ["dir_corr", "frac_lin", "frac_nonlin", "frac_context"]


def simulate(J=8, n_per=150, n_target=20, n_null=220, n_bg=60, seed=3):
    """Poisson counts; column 0 is the source, then candidates (the first n_target respond), then background."""
    rng = np.random.default_rng(seed)
    N = J * n_per
    sample = np.repeat(np.arange(J), n_per)
    celltype = rng.choice(3, N, p=[0.45, 0.35, 0.20])
    t = rng.uniform(size=N)
    x = 0.8 * (t - 0.5) + np.array([0.0, 0.4, -0.3])[celltype] + rng.normal(0, 0.3, J)[sample] + rng.normal(0, 0.6, N)
    phi = (x - x.mean()) / x.std()
    G = n_target + n_null
    beta = np.zeros(G)
    beta[:n_target] = rng.choice([-1, 1], n_target) * rng.uniform(0.15, 0.4, n_target)
    log_lam = (rng.normal(0, 1, G + n_bg)[None, :] + 0.3 * rng.normal(size=(1, G + n_bg)) * (t[:, None] - 0.5)
               + rng.normal(0, 0.2, (3, G + n_bg))[celltype] + rng.normal(0, 0.3, (N, G + n_bg)))
    log_lam[:, :G] += beta[None, :] * phi[:, None]
    lam = np.column_stack([np.exp(x + 1.0), np.exp(log_lam)])
    L = rng.lognormal(np.log(3000), 0.4, N)
    counts = rng.poisson(L[:, None] * lam / lam.sum(1, keepdims=True)).astype(np.float64)
    return dict(counts=counts, src=0, cand=np.arange(1, G + 1), sample=sample, celltype=celltype, t_obs=t)


@pytest.fixture(scope="module")
def data():
    return simulate()


@pytest.fixture(scope="module")
def ref(data):
    return run_pag(data, return_u=True)


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    ok = ~np.isnan(a)
    return float(np.max(np.abs(a[ok] - b[ok]), initial=0.0))


@pytest.mark.parametrize("fmt", ["dense", "csr"])
@pytest.mark.parametrize("chunk", [None, 48, 50])
def test_chunk_and_sparse(data, ref, fmt, chunk):
    dat = data if fmt == "dense" else dict(data, counts=sp.csr_matrix(data["counts"]))
    o = run_pag(dat, gene_chunk=chunk, return_u=True)
    main = max(maxdiff(ref[k], o[k]) for k in KEYS if k not in DECOMP)
    main = max(main, max(maxdiff(x, y) for x, y in zip(ref["u"], o["u"])), abs(ref["d0"] - o["d0"]))
    dec = max(maxdiff(ref[k], o[k]) for k in DECOMP)
    assert main == 0.0
    # OpenBLAS column blocking: blocks that are not a multiple of 8 change the last bits of the decomposition
    assert dec == 0.0 if chunk is None or chunk % 8 == 0 else dec < 1e-14


def test_depth_array(data, ref):
    C = data["counts"]
    d = robust_depth(C, 0)
    assert np.array_equal(d, robust_depth(sp.csr_matrix(C), 0))
    o = run_pag(dict(data, counts=sp.csr_matrix(C)), depth=d, gene_chunk=48)
    assert max(maxdiff(ref[k], o[k]) for k in KEYS) == 0.0

    excl = np.maximum(C.sum(1) - C[:, 0], 1.0)
    a, b = run_pag(data, depth="excl"), run_pag(data, depth=excl)
    assert max(maxdiff(a[k], b[k]) for k in KEYS) == 0.0


@pytest.mark.parametrize("bad", ["short", "zero", "name"])
def test_depth_invalid(data, bad):
    n = data["counts"].shape[0]
    depth = {"short": np.ones(n - 1), "zero": np.r_[0.0, np.ones(n - 1)], "name": "external"}[bad]
    with pytest.raises(ValueError):
        run_pag(data, depth=depth)


def test_anndata(data):
    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    from pag import run_pag_anndata

    C = data["counts"][:, :241]
    X = sp.csr_matrix(np.hstack([C[:, :100], np.zeros((C.shape[0], 3)), C[:, 100:]]).astype(np.float32))
    names = ["src"] + [f"g{i}" for i in range(1, X.shape[1])]
    zero = names[100:103]
    obs = pd.DataFrame({"sample": [f"s{j}" for j in data["sample"]],
                        "ct": pd.Categorical(data["celltype"].astype(str)),
                        "time": data["t_obs"]}, index=[f"c{i}" for i in range(X.shape[0])])
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=names))
    res = run_pag_anndata(adata, "src", "sample", celltype_key="ct", time_key="time", gene_chunk=64)

    assert list(res.index) == names[1:]
    assert sp.issparse(adata.X)
    assert res.loc[zero].isna().all().all()
    tested = res.drop(index=zero)
    assert tested[["T", "p", "q_bh"]].notna().all().all()
    assert set(tested["response_type"]) <= {"linear+", "linear-", "nonlinear", "context", "mixed"}
    direct = run_pag(dict(data, counts=C, cand=np.arange(1, 241)))
    assert max(maxdiff(direct[k], tested[k].to_numpy()) for k in ["T", "p", "r_proj", "psi", "r2", "dir_corr"]) == 0.0

    for keys in (dict(celltype_key="ct"), dict(time_key="time")):
        part = run_pag_anndata(adata, "src", "sample", gene_chunk=64, **keys).drop(index=zero)
        fr = part[["frac_lin", "frac_nonlin", "frac_context"]].to_numpy()
        assert np.isfinite(fr).all() and np.allclose(fr.sum(1), 1.0)


@pytest.mark.parametrize("drop", ["t_obs", "celltype"])
def test_partial_state(data, drop):
    part = {k: v for k, v in data.items() if k != drop}
    o = run_pag(part)
    fr = np.column_stack([o["frac_lin"], o["frac_nonlin"], o["frac_context"]])
    assert np.isfinite(o["T"]).all() and np.isfinite(fr).all() and np.allclose(fr.sum(1), 1.0)
    assert np.mean(o["frac_context"]) > 0


def test_no_state_keys_equals_state_false(data):
    bare = {k: v for k, v in data.items() if k not in ("t_obs", "celltype")}
    a, b = run_pag(bare), run_pag(data, state=False)
    assert max(maxdiff(a[k], b[k]) for k in KEYS) == 0.0


def test_robust_depth_cell_chunk(data):
    C = data["counts"]
    ref = robust_depth(C, 0, cell_chunk=None)
    assert np.array_equal(ref, robust_depth(C, 0))
    for M in (C, sp.csr_matrix(C)):
        assert np.max(np.abs(robust_depth(M, 0, cell_chunk=64) - ref) / ref) < 1e-12
