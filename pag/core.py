"""Predictive association gain of a source gene on candidate genes in multi-sample single-cell counts.

A flexible source response is learned by hierarchical ridge regression (gamma-GCV) on nuisance-adjusted
expression and scored on held-out biological samples in sequential order; the per-sample scores are
combined into a t statistic with robust empirical-Bayes variance moderation across genes.
"""
import numpy as np
from scipy import sparse, special, stats

from pag._basis import x_basis, z_basis


def _col(C, j):
    return C[:, [j]].toarray().ravel() if sparse.issparse(C) else C[:, j]


def robust_depth(C, src, n_iter=8, max_genes=3000, cell_chunk=8192):
    """Source-excluded NB-IRLS robust size factor per cell.

    Weighted-median initialization, then alternating updates of per-gene overdispersion phi_g, cell size
    factors s_i and gene shares mu_g with NB weights w_ig = 1 / (1 + phi_g s_i mu_g), on the max_genes most
    abundant non-source genes. Rescaled to the median source-excluded library size.
    C: cells x genes counts (numpy or scipy.sparse); src: source column.
    Cell-side steps run on blocks of cell_chunk rows (None = one block) and gene-side sums are accumulated
    over blocks, so memory is bounded by a cell_chunk x max_genes dense block.
    """
    N, P = C.shape
    mask = np.ones(P, dtype=bool)
    mask[src] = False
    if sparse.issparse(C):
        # exact, hence identical to the dense path, for integer counts
        d_excl = np.asarray(C.sum(1, dtype=float)).ravel() - _col(C, src)
        gene_tot = np.asarray(C.sum(0, dtype=float)).ravel()[mask]
    else:
        Cm = C[:, mask]
        d_excl, gene_tot = Cm.sum(1, dtype=float), Cm.sum(0, dtype=float)
        del Cm
    d_safe = np.maximum(d_excl, 1.0)
    med_d = float(np.median(d_safe))

    cols = np.flatnonzero(mask)
    act = gene_tot > 0
    cols, gene_tot = cols[act], gene_tot[act]
    if len(cols) > max_genes:
        top = np.argpartition(gene_tot, -max_genes)[-max_genes:]
        cols, gene_tot = cols[top], gene_tot[top]
    step = N if cell_chunk is None else max(int(cell_chunk), 1)
    blocks = [slice(a, min(a + step, N)) for a in range(0, N, step)]

    def block(b):
        # float64 IRLS also for float32 input (AnnData X); C order keeps the axis-0 sums identical for
        # dense (fancy indexing gives F order) and sparse input
        M = C[b][:, cols]
        return np.asarray(M.toarray() if sparse.issparse(M) else M, dtype=float, order="C")

    mu = gene_tot / np.maximum(gene_tot.sum(), 1.0)

    # gene_tot / N equals the column mean exactly for integer counts
    ref = gene_tot / N >= 0.5
    if ref.sum() < 10:
        ref = np.ones(len(cols), dtype=bool)
    w_ref = mu[ref] / mu[ref].sum()
    s = np.empty(N)
    for b in blocks:
        ratios = block(b)[:, ref] / mu[None, ref]
        order = np.argsort(ratios, axis=1)
        r_sorted = np.take_along_axis(ratios, order, axis=1)
        del ratios
        w_cum = np.cumsum(w_ref[order], axis=1)
        del order
        med_idx = (w_cum >= 0.5).argmax(axis=1)
        del w_cum
        s[b] = r_sorted[np.arange(len(med_idx)), med_idx]
        del r_sorted
    s = np.where(s > 0, s, d_safe)

    med_s = float(np.median(s))
    if med_s > 0:
        s = s * (med_d / med_s)
    mu = np.maximum(gene_tot / max(float(s.sum()), 1.0), 1e-12)

    G = len(cols)
    for _ in range(n_iter):
        num_phi, den_phi = np.zeros(G), np.zeros(G)
        for b in blocks:
            Cb = block(b)
            yhat = s[b, None] * mu[None, :]
            Cb -= yhat
            Cb **= 2
            Cb -= yhat
            num_phi += Cb.sum(0)
            yhat **= 2
            den_phi += yhat.sum(0)
        den_phi += 1e-8
        phi = np.clip(num_phi / den_phi, 0.0, 1e4)

        # s_i depends only on its own row; mu_g then uses the updated s_i of the same block
        mu_num, mu_den = np.zeros(G), np.zeros(G)
        for b in blocks:
            Cb = block(b)
            sb = s[b]
            w = sb[:, None] * mu[None, :]
            w *= phi[None, :]
            w += 1.0
            np.divide(1.0, w, out=w)
            s_num = (w * Cb).sum(1)
            s_den = (w * mu[None, :]).sum(1)
            valid_s = (s_den > 1e-12) & (s_num > 0)
            sb = np.where(valid_s, s_num / np.maximum(s_den, 1e-12), sb)
            np.multiply(sb[:, None], mu[None, :], out=w)
            w *= phi[None, :]
            w += 1.0
            np.divide(1.0, w, out=w)
            mu_num += (w * Cb).sum(0)
            mu_den += (w * sb[:, None]).sum(0)
            s[b] = sb
        mu = np.maximum(mu_num / np.maximum(mu_den, 1e-12), 1e-12)

        med_s = float(np.median(s))
        if med_s > 0:
            scale = med_d / med_s
            s = s * scale
            mu = mu / scale

    return np.maximum(s, 1.0)


def _depth(C, src, depth):
    if not isinstance(depth, str):
        d = np.asarray(depth, dtype=float)
        if d.shape != (C.shape[0],) or not np.all(d > 0):
            raise ValueError("depth array must be positive with length n_cells")
        return d
    if depth == "robust":
        return robust_depth(C, src)
    tot = np.asarray(C.sum(1)).ravel()
    if depth == "excl":
        return np.maximum(tot - _col(C, src), 1.0)
    if depth == "total":
        return np.maximum(tot, 1.0)
    raise ValueError(f"unknown depth {depth!r}")


def _log_norm(C, cols, d):
    if not sparse.issparse(C):
        return np.log1p(1e4 * C[:, cols] / d[:, None])
    M = C[:, cols].tocoo()
    M.sum_duplicates()
    Y = np.zeros(M.shape)
    Y[M.row, M.col] = np.log1p(1e4 * M.data / d[M.row])
    return Y


def _fit_from_stats(A, B, yy, n, iz, ix, k_train=0, n_lin=1,
                    n_grid=20, taus=(1.0, 4.0, 16.0, 64.0, 1e6), gamma_gcv=1.4):
    """Nuisance fit and two-tier hierarchical ridge (linear column unpenalised by tau) with Wood gamma-GCV."""
    pz, px = len(iz), len(ix)
    G = B.shape[1]
    Azz = A[np.ix_(iz, iz)].copy()
    ridge_z = max(1e-8, min(1e-2, 1.0 / max(float(n), 1.0)))
    Azz[np.diag_indices(pz)] += ridge_z * np.trace(Azz) / max(pz, 1) + 1e-10
    Azx = A[np.ix_(iz, ix)]
    Axx = A[np.ix_(ix, ix)]
    Bz, Bx = B[iz], B[ix]

    Gam = np.linalg.solve(Azz, Bz)
    Pi = np.linalg.solve(Azz, Azx)
    Arr = Axx - Azx.T @ Pi
    c0 = Bx - Pi.T @ Bz
    ee = np.maximum(yy - (Bz * Gam).sum(0), 1e-12)

    df_base = pz + k_train
    sig_eps = np.sqrt(ee / max(float(n) - df_base, 1.0))

    taus_use = (1.0,) if px <= n_lin else taus
    best_gcv = np.full(G, np.inf)
    best_dlt = np.zeros((px, G))

    for tau in taus_use:
        scale = np.ones(px)
        if px > n_lin:
            scale[n_lin:] = 1.0 / np.sqrt(tau)
        Arr_s = (Arr * scale[:, None]) * scale[None, :]
        c0_s = c0 * scale[:, None]
        e, Q = np.linalg.eigh((Arr_s + Arr_s.T) / 2.0)
        keep = e > 1e-10 * max(e.max(), 1e-300)
        if not np.any(keep):
            continue
        e, Q = e[keep], Q[:, keep]
        c = Q.T @ c0_s
        C2 = (c ** 2) / e[:, None]
        lams = e.max() * np.logspace(-6, 1, n_grid)

        tau_best = np.full(G, np.inf)
        tau_lam = np.full(G, lams[-1])
        for lam in lams:
            sk = e / (e + lam)
            rss = np.maximum(ee - ((2.0 * sk - sk ** 2)[:, None] * C2).sum(0), 1e-300)
            g = rss / max(float(n) - df_base - gamma_gcv * sk.sum(), 1.0) ** 2
            upd = g < tau_best
            tau_best[upd] = g[upd]
            tau_lam[upd] = lam

        better = tau_best < best_gcv
        if np.any(better):
            dlt_s = Q @ (c[:, better] / (e[:, None] + tau_lam[None, better]))
            best_dlt[:, better] = scale[:, None] * dlt_s
            best_gcv[better] = tau_best[better]

    return Gam, Pi, best_dlt, sig_eps


def _eb_moderate(s2, df, d0_max=25.0, robust=True, alpha_rob=0.05):
    """Capped empirical-Bayes variance moderation; returns (s2_post, df_post, d0).

    With robust=True the prior weight of a gene shrinks with its upper-tail F p-value, so genes with
    outlying high variance keep their own variance.
    """
    G = len(s2)
    valid = np.isfinite(s2) & (s2 > 1e-300)
    if valid.sum() < 10 or df < 1:
        return s2, np.full(G, float(df)), 0.0

    e = np.log(s2[valid]) - special.digamma(df / 2.0) + np.log(df / 2.0)
    emean = float(e.mean())
    evar = float(e.var(ddof=1))
    target = evar - float(special.polygamma(1, df / 2.0))

    if target <= 1e-8:
        d0 = d0_max
    else:
        lo, hi = np.log(1e-3), np.log(d0_max)
        if special.polygamma(1, np.exp(lo) / 2.0) <= target:
            d0 = float(np.exp(lo))
        elif special.polygamma(1, np.exp(hi) / 2.0) >= target:
            d0 = d0_max
        else:
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if special.polygamma(1, np.exp(mid) / 2.0) > target:
                    lo = mid
                else:
                    hi = mid
            d0 = float(np.exp(0.5 * (lo + hi)))

    s02 = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))

    if robust:
        ratio = np.where(valid, s2 / max(s02, 1e-300), 1.0)
        p_hi = stats.f.sf(ratio, df, d0)
        d0_vec = np.where(valid, d0 * np.clip(p_hi / alpha_rob, 0.0, 1.0), 0.0)
    else:
        d0_vec = np.where(valid, d0, 0.0)

    s2_post = (d0_vec * s02 + df * s2) / (d0_vec + df)
    df_post = df + d0_vec
    return s2_post, df_post, d0


def _sample_design(W, sample, within):
    rows = [np.where(sample == s)[0] for s in np.unique(sample)]
    Ws = [W[idx] - W[idx].mean(0) if within else W[idx] for idx in rows]
    A = np.array([Wj.T @ Wj for Wj in Ws])
    n = np.array([len(idx) for idx in rows])
    return rows, Ws, A, n


def _sample_response(Y, rows, Ws, within):
    B, yy, Ys = [], [], []
    for idx, Wj in zip(rows, Ws):
        Yj = Y[idx] - Y[idx].mean(0) if within else Y[idx]
        B.append(Wj.T @ Yj)
        yy.append((Yj ** 2).sum(0))
        Ys.append(Yj)
    return np.array(B), np.array(yy), Ys


def run_pag(data, flex=True, state=True, within=True, depth="robust",
            n_orders=10, burn_in=1, eb_moderate=True, d0_max=25.0,
            eb_robust=True, gamma_gcv=1.4, seed=0, return_u=False, gene_chunk=None):
    """Test a source gene against candidate genes.

    data: dict with counts (cells x genes, numpy or scipy.sparse), src (source column), cand (candidate
    columns), sample (biological sample per cell), and optionally celltype and t_obs (stage covariate).
    The state covariates present in data are adjusted for; state=False ignores both.
    depth: "robust" | "excl" | "total" | positive length-N array.
    gene_chunk: candidates per block (None = one block). The design and per-sample W'W are shared and
    EB moderation is applied once per order to the s2 of all candidates, so T, p, df and the effect sizes
    do not depend on gene_chunk. dir_corr / frac_* use BLAS products over the block's columns and can
    differ at ~1e-15 when gene_chunk is not a multiple of 8 (OpenBLAS column blocking).
    """
    C, src = data["counts"], data["src"]
    cand = np.asarray(data["cand"])
    G = len(cand)
    d = _depth(C, src, depth)
    xs = _col(C, src)
    X = np.log1p(1e4 * xs / d)
    det = (xs > 0).astype(float)
    ct = data.get("celltype") if state else None
    t = data.get("t_obs") if state else None
    BZ = z_basis(np.log(d), celltype=ct, t=t)
    BX, n_shape = x_basis(X, det, flex=flex, celltype=ct, t=t)
    if not within:
        BZ = np.column_stack([np.ones(len(X)), BZ])

    W = np.column_stack([BZ, BX])
    iz = np.arange(BZ.shape[1])
    ix = np.arange(BZ.shape[1], W.shape[1])
    rows, Ws, A, n = _sample_design(W, data["sample"], within)
    J = len(rows)
    m = J - burn_in
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(J) for _ in range(n_orders)]
    A_tot, n_tot = A.sum(0), float(n.sum())

    # u is kept for all genes so that proj = a @ u is one product over all columns, as in the unchunked fit
    u_all = np.zeros((n_orders, m, G))
    a_all = np.zeros((n_orders, m))
    res = {k: np.zeros(G) for k in ("psi", "r2", "r_proj", "slope", "dc_rh", "en_h", "en_lin", "en_shape")}
    dc_rr = 0.0
    step = max(G if gene_chunk is None else int(gene_chunk), 1)

    for g0 in range(0, G, step):
        gi = slice(g0, min(g0 + step, G))
        B, yy, Ys = _sample_response(_log_norm(C, cand[gi], d), rows, Ws, within)

        for o, order in enumerate(orders):
            cumA = A[order[:burn_in]].sum(0)
            cumB = B[order[:burn_in]].sum(0)
            cumy = yy[order[:burn_in]].sum(0)
            cumn = float(n[order[:burn_in]].sum())

            u_list, w_list = [], []
            for k in range(burn_in, J):
                j = order[k]
                Gam, Pi, dlt, sig_eps = _fit_from_stats(cumA, cumB, cumy, cumn, iz, ix,
                                                        k_train=(k if within else 0), gamma_gcv=gamma_gcv)
                Wj, Yj = Ws[j], Ys[j]
                Zj, Xj = Wj[:, iz], Wj[:, ix]
                eps = Yj - Zj @ Gam
                h = (Xj - Zj @ Pi) @ dlt
                rms = np.sqrt((h ** 2).mean(0))
                rms = np.where(rms < 1e-15, np.inf, rms)

                scale_k = np.maximum(sig_eps, 1e-12) / np.sqrt(float(len(Yj)))
                u_list.append((eps * h / rms).mean(0) / scale_k)
                w_list.append(np.sqrt(cumn))

                cumA = cumA + A[j]
                cumB = cumB + B[j]
                cumy = cumy + yy[j]
                cumn = cumn + float(n[j])

            u_all[o, :, gi] = np.array(u_list)
            w = np.array(w_list, dtype=float)
            a_all[o] = w / np.linalg.norm(w)

        # leave-one-sample-out effect sizes; the response-type decomposition of h_j = R_j delta is
        # diagnostic only and never feeds back into T / p / effects
        B_tot, yy_tot = B.sum(0), yy.sum(0)
        Gc = B.shape[2]
        S = np.zeros((J, Gc))
        V = np.zeros((J, Gc))
        E = np.zeros((J, Gc))
        dc_rh = np.zeros(Gc)
        en_h = np.zeros(Gc)
        en_lin = np.zeros(Gc)
        en_shape = np.zeros(Gc)
        dc_rr = 0.0
        for j in range(J):
            Gam, Pi, dlt, _ = _fit_from_stats(A_tot - A[j], B_tot - B[j], yy_tot - yy[j], n_tot - float(n[j]),
                                              iz, ix, k_train=(J - 1 if within else 0), gamma_gcv=gamma_gcv)
            Wj, Yj = Ws[j], Ys[j]
            Zj, Xj = Wj[:, iz], Wj[:, ix]
            eps = Yj - Zj @ Gam
            h = (Xj - Zj @ Pi) @ dlt
            S[j] = (eps * h).sum(0)
            V[j] = (h ** 2).sum(0)
            E[j] = (eps ** 2).sum(0)

            Rj = Xj - Zj @ Pi
            Rc = Rj - Rj.mean(0)
            hc = h - h.mean(0)
            r_lin = Rc[:, 0]
            rl2 = float(r_lin @ r_lin)
            rlh = r_lin @ hc
            dc_rh += rlh
            dc_rr += rl2
            en_h += (hc ** 2).sum(0)
            if rl2 > 1e-300:
                en_lin += rlh ** 2 / rl2
            Rsh = Rc[:, :n_shape]
            coef = np.linalg.lstsq(Rsh, hc, rcond=None)[0]
            en_shape += ((Rsh @ coef) ** 2).sum(0)
        del B, yy, Ys

        Ssum = S.sum(0)
        Vsum = np.maximum(V.sum(0), 1e-300)
        Esum = np.maximum(E.sum(0), 1e-300)
        psi = np.where(Ssum > 0, np.maximum(Ssum ** 2 - (S ** 2).sum(0), 0.0) / (n_tot * Vsum), 0.0)
        res["psi"][gi] = psi
        res["r2"][gi] = psi / (Esum / n_tot)
        res["r_proj"][gi] = Ssum / np.sqrt(Vsum * Esum)
        res["slope"][gi] = Ssum / Vsum
        res["dc_rh"][gi], res["en_h"][gi], res["en_lin"][gi], res["en_shape"][gi] = dc_rh, en_h, en_lin, en_shape

    Ts, df_effs, d0s = [], [], []
    for o in range(n_orders):
        u = u_all[o]
        proj = a_all[o] @ u
        s2 = np.maximum(((u ** 2).sum(0) - proj ** 2) / max(m - 1, 1), 0.0)
        if eb_moderate and G >= 20:
            s2_mod, df_eff, d0 = _eb_moderate(s2, m - 1, d0_max=d0_max, robust=eb_robust)
        else:
            s2_mod, df_eff, d0 = s2, np.full(G, float(m - 1)), 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            T_r = np.where(s2_mod > 1e-300, proj / np.sqrt(s2_mod), 0.0)
        Ts.append(np.where(np.isfinite(T_r), T_r, 0.0))
        df_effs.append(df_eff)
        d0s.append(d0)

    T = np.mean(Ts, 0)
    df_final = np.mean(df_effs, axis=0)
    p = stats.t.sf(T, df=df_final)

    en_h = res["en_h"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = en_h > 1e-300
        dir_corr = np.where(ok, res["dc_rh"] / np.sqrt(max(dc_rr, 1e-300) * np.where(ok, en_h, 1.0)), np.nan)
        frac_lin = np.where(ok, res["en_lin"] / np.where(ok, en_h, 1.0), np.nan)
        frac_shape = np.where(ok, res["en_shape"] / np.where(ok, en_h, 1.0), np.nan)
    frac_lin = np.clip(frac_lin, 0.0, 1.0)
    frac_nonlin = np.maximum(np.minimum(frac_shape, 1.0) - frac_lin, 0.0)
    frac_context = np.maximum(1.0 - (frac_lin + frac_nonlin), 0.0)

    out = dict(
        T=T, p=p, df=df_final,
        psi=res["psi"], r2=res["r2"], r_proj=res["r_proj"], slope=res["slope"], m=m,
        dir_corr=dir_corr, frac_lin=frac_lin, frac_nonlin=frac_nonlin, frac_context=frac_context,
        d0=float(np.mean(d0s)),
    )
    if return_u:
        out["u"] = list(u_all)
    return out
