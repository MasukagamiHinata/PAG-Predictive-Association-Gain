import numpy as np


def ns_basis(x, knots):
    """Natural cubic spline basis without intercept: [x, N_3(x), ..., N_K(x)] (ESL eq. 5.4-5.5)."""
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    K = len(k)
    cols = [x]
    if K >= 3:
        def d(kk):
            return (np.clip(x - k[kk], 0, None) ** 3 - np.clip(x - k[-1], 0, None) ** 3) / (k[-1] - k[kk])
        dK1 = d(K - 2)
        for kk in range(K - 2):
            cols.append(d(kk) - dK1)
    return np.column_stack(cols)


def standardize(B):
    s = B.std(0)
    s[s < 1e-12] = 1.0
    return (B - B.mean(0)) / s


def onehot(c, drop_first=True):
    levels = np.unique(c)
    M = (c[:, None] == levels[None, :]).astype(float)
    return M[:, 1:] if drop_first else M


def z_basis(data, logd, state=True):
    """Nuisance design: depth spline, and with state also time spline, cell type and their depth interactions."""
    q = np.quantile(logd, [0.05, 0.275, 0.5, 0.725, 0.95])
    cols = [ns_basis(logd, q)]
    if state:
        t = data["t_obs"]
        tq = np.quantile(t, [0.05, 0.275, 0.5, 0.725, 0.95])
        Bt = ns_basis(t, tq)
        Oc = onehot(data["celltype"])
        ld = logd - logd.mean()
        cols += [Bt, Oc, ld[:, None] * Bt, ld[:, None] * Oc, Bt[:, :1] * Oc]
    return standardize(np.column_stack(cols))


def x_basis(data, X, detected, flex=True, state=True):
    """Source design and the number of its leading shape columns.

    Columns: X (linear), detected + spline of X (non-linear shape), X * cell type and X * time (context).
    """
    if not flex:
        return standardize(X[:, None]), 1
    cols = [X[:, None], detected[:, None]]
    pos = X[X > 0]
    if len(pos) > 20:
        kn = np.quantile(pos, [0.05, 0.35, 0.65, 0.95])
        nl = ns_basis(X, kn)[:, 1:]
        if nl.shape[1] > 0:
            cols.append(nl)
    n_shape = sum(c.shape[1] for c in cols)
    if state:
        Oc = onehot(data["celltype"], drop_first=False)
        t = data["t_obs"] - 0.5
        cols += [X[:, None] * Oc, (X * t)[:, None]]
    return standardize(np.column_stack(cols)), n_shape
