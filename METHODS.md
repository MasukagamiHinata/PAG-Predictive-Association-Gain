# PAG (Predictive Association Gain): Statistical Methods

This document specifies the statistical model, estimation algorithms, inferential properties, and computational architecture implemented in `pag`.

---

## 1. Problem Formulation and Estimand

Let $i \in \lbrace 1, \dots, N\rbrace $ index cells drawn from $J$ independent biological samples (donors or replicates) $j \in \lbrace 1, \dots, J\rbrace $, each containing $n_j$ cells ($\sum_{j=1}^J n_j = N$). For a fixed source gene with expression $X_i$ (e.g., a transcription factor), a target gene $Y_{ig}$ ($g \in \lbrace 1, \dots, G\rbrace $), and cell-level nuisance covariates $Z_i$ (sequencing depth and optional biological state: cell type and/or a continuous stage covariate), define the conditional expectations
$$\mu_g(Z) = \mathbb{E}[Y_g \mid Z], \qquad \mu_g(X, Z) = \mathbb{E}[Y_g \mid X, Z].$$

PAG targets the conditional predictive variance reduction gained by adding $X$ to $Z$:
$$\Psi_g = \mathbb{E}\big[(Y_g - \mu_g(Z))^2\big] - \mathbb{E}\big[(Y_g - \mu_g(X, Z))^2\big] = \mathbb{E}\big[(\mu_g(X, Z) - \mu_g(Z))^2\big] = \mathbb{E}\big[(Y_g - \mu_g(Z))(\mu_g(X, Z) - \mu_g(Z))\big].$$

Two structural properties follow from this definition:

1. **Unified one-sided detection.** Under the conditional mean independence null $H_{0,g}: \mathbb{E}[Y_g \mid X, Z] = \mathbb{E}[Y_g \mid Z]$ almost surely, $\Psi_g = 0$. Under any conditional mean dependence (activation, repression, non-monotonic threshold/window responses, or cell-type/state-restricted regulation), $\Psi_g > 0$. All response shapes are tested jointly with a single one-sided test.
2. **Within-sample design (`within=True`).** Both the design matrix and target expression are centered within each biological sample $j$. Sample-level mean shifts (donors in which both $X$ and $Y_g$ are globally elevated) are excluded from the estimand by construction.

---

## 2. Preprocessing and NB-IRLS Robust Depth

Given raw UMI counts $C \in \mathbb{R}_{\ge 0}^{N \times P}$ (dense or sparse) with source column $s$, `robust_depth(C, src, n_iter=8, max_genes=3000, cell_chunk=8192)` estimates cell size factors without using $C_{i,s}$:

1. **Reference selection.** Compute the source-excluded library size $d_{i,\text{excl}} = \max(\sum_{p \neq s} C_{ip}, 1)$. Keep non-source genes with positive total count; if more than `max_genes` remain, keep the `max_genes` genes with the largest totals. Denote the kept set by $\mathcal{R}$ and the gene totals by $T_g = \sum_i C_{ig}$.
2. **Weighted-median initialization.** Set $\mu_g = T_g / \sum_{g' \in \mathcal{R}} T_{g'}$. Using the genes in $\mathcal{R}$ with mean count $T_g / N \ge 0.5$ (all of $\mathcal{R}$ if fewer than 10 qualify), initialize $s_i^{(0)}$ as the weighted median of the ratios $r_{ig} = C_{ig} / \mu_g$ with weights proportional to $\mu_g$ (50% breakdown point against co-varying background modules); non-positive values are replaced by $d_{i,\text{excl}}$. Rescale $s$ so that $\mathrm{median}_i(s_i) = \mathrm{median}_i(d_{i,\text{excl}})$ and set $\mu_g = \max\big(T_g / \sum_i s_i,  10^{-12}\big)$.
3. **NB-IRLS refinement.** Repeat `n_iter` times (default $8$), with $\hat{\lambda}_{ig} = s_i \mu_g$:
   - Method-of-moments overdispersion per gene:
     $$\hat{\phi}_g = \mathrm{clip} \left(\frac{\sum_i \big[(C_{ig} - \hat{\lambda}_{ig})^2 - \hat{\lambda}_{ig}\big]}{\sum_i \hat{\lambda}_{ig}^2 + 10^{-8}},  0,  10^4\right).$$
   - Negative binomial score weights $w_{ig} = (1 + \hat{\phi}_g s_i \mu_g)^{-1}$, which down-weight high-dispersion background modules symmetrically for up and down shifts.
   - Cell update $s_i \leftarrow \sum_g w_{ig} C_{ig} \big/ \sum_g w_{ig} \mu_g$ (kept unchanged when the numerator is $0$ or the denominator is $\le 10^{-12}$).
   - Gene update with weights $w'_{ig}$ recomputed from the updated $s_i$: $\mu_g \leftarrow \max\big(\sum_i w'_{ig} C_{ig} \big/ \max(\sum_i w'_{ig} s_i, 10^{-12}),  10^{-12}\big)$.
   - Rescale $s_i \leftarrow s_i \kappa$ and $\mu_g \leftarrow \mu_g / \kappa$ with $\kappa = \mathrm{median}_i(d_{i,\text{excl}}) / \mathrm{median}_i(s_i)$.
4. **Output and transformation.** $d_i = \max(s_i, 1)$. Transformed expressions are
   $$X_i = \log \left(1 + \frac{10^4 C_{i,s}}{d_i}\right), \qquad Y_{ig} = \log \left(1 + \frac{10^4 C_{ig}}{d_i}\right).$$

The weighted-median initialization and the cell-side IRLS steps run on blocks of `cell_chunk` rows; gene-side sums are accumulated over blocks in `float64`, so memory is bounded by one `cell_chunk` $\times$ `max_genes` dense block (`cell_chunk=None` or $N \le$ `cell_chunk` gives a single block). Other depth modes of `run_pag` are `depth="excl"` ($\max(\sum_p C_{ip} - C_{is}, 1)$), `depth="total"` ($\max(\sum_p C_{ip}, 1)$), or a positive array of length $N$ used as is (e.g., a precomputed `robust_depth`).

---

## 3. Basis Construction and Two-Tier Hierarchical Ridge

### 3.1 Nuisance ($B_Z$) and Source ($B_X$) Bases

Let $\ell_i = \log d_i$, $\tilde{\ell}_i = \ell_i - \bar{\ell}$, and $\text{det}_i = \mathbb{I}(C_{i,s} > 0)$. The state inputs, cell type $c_i$ (`celltype`) and stage $t_i$ (`t_obs`), may be supplied jointly, independently, or omitted; `state=False` ignores both. Natural cubic spline bases $\mathrm{NS}(\cdot)$ are without intercept (linear term plus truncated-power terms).

- **Nuisance basis $B_Z$:** $\mathrm{NS}(\ell)$ with knots at the 5, 27.5, 50, 72.5 and 95% quantiles of $\ell$. With `t_obs`: $\mathrm{NS}(t)$ (same quantile levels of $t$) and $\tilde{\ell} \cdot \mathrm{NS}(t)$. With `celltype`: one-hot indicators $O^{-}_{c}$ (first level dropped) and $\tilde{\ell} \cdot O^{-}_{c}$. With both: additionally $t \cdot O^{-}_{c}$ (linear spline column times cell type). All columns are standardized; with `within=False`, a global intercept column is prepended.
- **Source basis $B_X$:**
  - `flex=False`: the standardized linear term $X_i$ only.
  - `flex=True` (default): the linear term $X_i$ (column 0), $\text{det}_i$, and the non-linear natural spline terms of $X$ (knots at the 5, 35, 65 and 95% quantiles of positive $X_i$, linear column omitted; included only when more than 20 cells have $X_i > 0$). These leading columns are the *shape* block. Context columns follow: $X_i \cdot O_{c_i}$ (full one-hot, no reference level) when `celltype` is given, and $X_i (t_i - 0.5)$ when `t_obs` is given. All columns are standardized.

### 3.2 Orthogonalization and Hierarchical GCV Ridge

Let $W = [B_Z, B_X] \in \mathbb{R}^{N \times (p_z + p_x)}$. Within-sample centering subtracts sample means from $W$ and $Y$ in each sample $j$, yielding per-sample sufficient statistics $A_j = W_j^\top W_j$, $B_j = W_j^\top Y_j$, and $\text{yy}_j = \sum_{i \in j} Y_{ij}^2$.

Given a training set of $k_{\text{train}}$ samples totaling $n$ cells with summed statistics $(A, B, \text{yy})$:

1. **Stabilized nuisance projection.** Regularize the nuisance Gram block:
   $$\tilde{A}_{ZZ} = A_{ZZ} + \left(\rho_n \frac{\mathrm{tr}(A_{ZZ})}{\max(p_z, 1)} + 10^{-10}\right) I_{p_z}, \qquad \rho_n = \mathrm{clip} \left(\frac{1}{n}, 10^{-8}, 10^{-2}\right),$$
   and solve $\hat{\Gamma} = \tilde{A}_{ZZ}^{-1} B_Z$, $\hat{\Pi} = \tilde{A}_{ZZ}^{-1} A_{ZX}$. Orthogonalized source statistics are $A_{rr} = A_{XX} - A_{ZX}^\top \hat{\Pi}$ and $c_0 = B_X - \hat{\Pi}^\top B_Z$; the training residual sum of squares is $\text{ee}_g = \max(\text{yy}_g - B_{Z,g}^\top \hat{\Gamma}_g, 10^{-12})$, and
   $$\hat{\sigma}_{\varepsilon, g} = \sqrt{\frac{\text{ee}_g}{\max(n - \mathrm{df}_{\text{base}}, 1)}}, \qquad \mathrm{df}_{\text{base}} = p_z + k_{\text{train}} \cdot \mathbb{I}(\text{within}).$$
2. **Two-tier hierarchical penalty.** The linear column is penalized by $\lambda$ and all other source columns by $\tau \lambda$, via $v = (1, \tau^{-1/2}, \dots, \tau^{-1/2})^\top$, $A_{rr}^{(v)} = \mathrm{diag}(v) A_{rr} \mathrm{diag}(v)$, $c_0^{(v)} = \mathrm{diag}(v) c_0$. For each $\tau \in \lbrace 1, 4, 16, 64, 10^6\rbrace $ ($\tau = 1$ only when $p_x = 1$), $A_{rr}^{(v)} = Q \mathrm{diag}(e) Q^\top$ is diagonalized once (eigenvalues $\le 10^{-10} e_{\max}$ dropped), and with $c = Q^\top c_0^{(v)}$ all genes are evaluated on a 20-point log-spaced grid $\lambda \in e_{\max} \cdot [10^{-6}, 10^{1}]$. For each gene, $(\lambda, \tau)$ minimizes the gamma-GCV criterion
   $$\mathrm{GCV}_g(\lambda, \tau) = \frac{\max \big(\text{ee}_g - \sum_l (2 s_l - s_l^2)  c_{lg}^2 / e_l,  10^{-300}\big)}{\max \big(n - \mathrm{df}_{\text{base}} - \gamma_{\text{gcv}} \sum_l s_l,  1\big)^2}, \qquad s_l = \frac{e_l}{e_l + \lambda},$$
   with default $\gamma_{\text{gcv}} = 1.4$ (`gamma_gcv`). The coefficients are $\hat{\delta}_g = \mathrm{diag}(v)  Q  \big(c_g / (e + \lambda_g)\big)$.

---

## 4. Sequential Orthogonal $t$-Test and Robust EB Moderation

Inference uses sequential sample splitting over `n_orders` (default $10$) random permutations of $\lbrace 1, \dots, J\rbrace $ drawn from `numpy.random.default_rng(seed)`. This keeps each test sample out of the fit that scores it, which protects against within-sample cell-cell correlation, without the cross-fold dependence of leave-one-sample-out scores.

For an ordering $(j_1, \dots, j_J)$ with burn-in $b$ (`burn_in`, default $1$; $m = J - b$ test steps):

1. **Sequential out-of-sample scoring.** At step $k = b + 1, \dots, J$, fit $(\hat{\Gamma}^{(k)}, \hat{\Pi}^{(k)}, \hat{\delta}^{(k)}, \hat{\sigma}_{\varepsilon}^{(k)})$ from the summed statistics of $\lbrace j_1, \dots, j_{k-1}\rbrace $ ($n_{\text{train}, k}$ cells, $k_{\text{train}} = k - 1$). On sample $j_k$,
   $$\varepsilon_{j_k} = Y_{j_k} - B_{Z, j_k} \hat{\Gamma}^{(k)}, \qquad h_{j_k} = \big(B_{X, j_k} - B_{Z, j_k} \hat{\Pi}^{(k)}\big)\hat{\delta}^{(k)},$$
   $$u_{kg} = \frac{\frac{1}{n_{j_k}} \sum_{i \in j_k} \varepsilon_{ig}  h_{ig} / \mathrm{RMS}(h_{j_k, g})}{\max(\hat{\sigma}_{\varepsilon, g}^{(k)}, 10^{-12}) / \sqrt{n_{j_k}}},$$
   with $u_{kg} = 0$ if $\mathrm{RMS}(h_{j_k, g}) < 10^{-15}$.
2. **Predictable-weighted orthogonal $t$-statistic.** With predictable weights $w_k = \sqrt{n_{\text{train}, k}}$ and $a = w / \Vert w\Vert _2$,
   $$P_g = a^\top u_g, \qquad s_g^2 = \max \left(\frac{\Vert u_g\Vert _2^2 - P_g^2}{\max(m - 1, 1)},  0\right).$$
3. **Capped robust empirical-Bayes moderation (`eb_moderate=True`).** When $G \ge 20$ and at least 10 genes have finite $s_g^2 > 10^{-300}$, $s_g^2$ is shrunk with the conjugate prior $\sigma_g^{-2} \sim (d_0 s_0^2)^{-1} \chi^2_{d_0}$. Following Smyth's log-variance moments, with $e_g = \log s_g^2 - \psi(\tfrac{m-1}{2}) + \log\tfrac{m-1}{2}$, $d_0$ solves $\psi'(d_0/2) = \mathrm{Var}(e) - \psi'(\tfrac{m-1}{2})$ by bisection on $\log d_0 \in [\log 10^{-3}, \log d_{0,\max}]$ ($d_0 = d_{0,\max}$ when the right-hand side is $\le 10^{-8}$; `d0_max` default $25$), and $s_0^2 = \exp\big(\bar{e} + \psi(d_0/2) - \log(d_0/2)\big)$. With `eb_robust=True` (default), each gene gets
   $$d_{0,g} = d_0 \cdot \min \left(1,  \frac{\Pr\big(F_{m-1, d_0} > s_g^2 / s_0^2\big)}{0.05}\right),$$
   so genes with outlying high variance keep their own variance ($d_{0,g} = 0$ for genes with non-finite or zero $s_g^2$). Then
   $$\tilde{s}_g^2 = \frac{d_{0,g} s_0^2 + (m - 1) s_g^2}{d_{0,g} + m - 1}, \qquad \mathrm{df}_g = d_{0,g} + m - 1.$$
   `eb_moderate=False` gives $\tilde{s}_g^2 = s_g^2$ and $\mathrm{df}_g = m - 1$.
4. **Aggregation and multiple testing.** $T_{r,g} = P_g / \tilde{s}_g$ (set to $0$ when $\tilde{s}_g^2 \le 10^{-300}$ or non-finite) for each permutation $r = 1, \dots, R$; $T_g = \frac{1}{R}\sum_r T_{r,g}$, $\overline{\mathrm{df}}_g = \frac{1}{R}\sum_r \mathrm{df}_{r,g}$, and the one-sided $p_g = 1 - F_{t, \overline{\mathrm{df}}_g}(T_g)$. The reported `d0` is the mean over permutations of $d_0$ (before per-gene protection). `run_pag_anndata` skips candidates with zero total count (NaN rows) and computes Benjamini-Hochberg `q_bh` over the tested candidates.

---

## 5. LOSO Effect Estimation and Response Decomposition

Effect sizes, rankings, and response-type decompositions use full leave-one-sample-out (LOSO) fits with $J - 1$ training samples per fold ($k_{\text{train}} = J - 1$); they never feed back into $T_g$ or $p_g$.

For each sample $j$, fit $(\hat{\Gamma}^{(-j)}, \hat{\Pi}^{(-j)}, \hat{\delta}^{(-j)})$ from $(A_{\text{tot}} - A_j, B_{\text{tot}} - B_j, \text{yy}_{\text{tot}} - \text{yy}_j)$ and evaluate $\varepsilon_j$, $h_j$ on sample $j$. Accumulate
$$S_{jg} = \sum_{i \in j} \varepsilon_{ig} h_{ig}, \qquad V_{jg} = \sum_{i \in j} h_{ig}^2, \qquad E_{jg} = \sum_{i \in j} \varepsilon_{ig}^2,$$
with totals $S_{\cdot g}$, $V_{\cdot g}$, $E_{\cdot g}$ over $j$.

### 5.1 Effect Sizes and Ranking Metrics

- **Debiased predictive association gain (`psi`):**
  $$\hat{\psi}_g = \mathbb{I}(S_{\cdot g} > 0) \frac{\max \big(S_{\cdot g}^2 - \sum_{j} S_{jg}^2,  0\big)}{N   V_{\cdot g}},$$
  where subtracting $\sum_j S_{jg}^2$ removes the within-sample term of $S_{\cdot g}^2$.
- **Projected variance explained (`r2`):** $\hat{\psi}_g / (E_{\cdot g} / N)$.
- **Ranking score (`r_proj`):** $S_{\cdot g} / \sqrt{V_{\cdot g} E_{\cdot g}}$, a signed projected correlation without zero-clipping ties.
- **Calibration slope (`slope`):** $S_{\cdot g} / V_{\cdot g}$.

($V_{\cdot g}$ and $E_{\cdot g}$ are floored at $10^{-300}$.)

### 5.2 Response Decomposition

In each fold, let $R_j = B_{X,j} - B_{Z,j} \hat{\Pi}^{(-j)}$ (columns centered within sample $j$), $r_j$ its linear column (column 0), $R^{\text{shape}}_j$ its leading shape block (linear, detection and spline columns; Section 3.1), and $\bar{h}_{jg}$ the centered LOSO prediction. Summed over folds:
$$H_g = \sum_j \Vert \bar{h}_{jg}\Vert ^2, \qquad L_g = \sum_j \frac{(r_j^\top \bar{h}_{jg})^2}{\Vert r_j\Vert ^2}, \qquad M_g = \sum_j \big\Vert \mathcal{P}_{R^{\text{shape}}_j}  \bar{h}_{jg}\big\Vert ^2,$$
where $\mathcal{P}$ is the least-squares projection onto the column span. Then

- **`dir_corr`** $= \sum_j r_j^\top \bar{h}_{jg} \big/ \sqrt{\sum_j \Vert r_j\Vert ^2 \cdot H_g}$: positive for net activation, negative for repression, near $0$ for symmetric or sign-reversing responses.
- **`frac_lin`** $= \mathrm{clip}(L_g / H_g, 0, 1)$, **`frac_nonlin`** $= \max \big(\min(M_g / H_g, 1) - f_{\mathrm{lin}},  0\big)$, **`frac_context`** $= \max(1 - f_{\mathrm{lin}} - f_{\mathrm{nonlin}},  0)$.

The three fractions are nested projections (linear $\subset$ shape $\subset$ full source basis), are non-negative, and sum to $1$; all four metrics are NaN when $H_g \le 10^{-300}$. `run_pag_anndata` labels `response_type` as `linear+` / `linear-` (`frac_lin` $\ge 0.5$, by the sign of `dir_corr`), else `nonlinear` (`frac_nonlin` $\ge 0.5$), else `context` (`frac_context` $\ge 0.5$), else `mixed`.

---

## 6. Theoretical Properties

Under independent biological samples $j = 1, \dots, J$ (allowing arbitrary within-sample cell-cell dependence):

- **Proposition 1 (Martingale zero mean).** Because $(\hat{\Gamma}^{(k)}, \hat{\Pi}^{(k)}, \hat{\delta}^{(k)}, \hat{\sigma}_{\varepsilon}^{(k)})$ and $w_k$ are $\mathcal{F}_{k-1}$-measurable, $\mathbb{E}[u_{kg} \mid \mathcal{F}_{k-1}, X_{j_k}, Z_{j_k}] = 0$ under $H_{0,g}$, regardless of within-sample correlation or overdispersion.
- **Proposition 2 (Asymptotic normality).** Under Lindeberg-type moment conditions as $n_{j_k} \to \infty$, the scores form a martingale difference array with asymptotically Gaussian increments.
- **Proposition 3 (Double robustness).** The leading nuisance-estimation bias in $\mathbb{E}[\varepsilon h]$ scales as the product $\Vert \hat{\mu}_g(Z) - \mu_g(Z)\Vert _2 \cdot \Vert \hat{\mathbb{E}}[B_X \mid Z] - \mathbb{E}[B_X \mid Z]\Vert _2$, as for orthogonalized conditional-independence scores (GCM/PCM).
- **Proposition 4 (Lower-bound property of $\hat{\psi}$).** By Cauchy-Schwarz, $\mathrm{Cov}(\varepsilon_g, h_g)^2 / \mathrm{Var}(h_g) \le \Psi_g$ for any predictor $h_g(X, Z)$, with equality when $h_g \propto \mu_g(X, Z) - \mu_g(Z)$.
- **Proposition 5 (Orthogonal weighted $t$-distribution).** For Gaussian null scores $u_g \sim \mathcal{N}(0, \sigma_g^2 I_m)$ and a fixed predictable unit vector $a$, Cochran's theorem gives $P_g \perp s_g^2$ and $P_g / s_g \sim t_{m-1}$. When $\mathbb{E}[u_g] \propto a$, signal growth across steps does not enter $s_g^2$.
- **Proposition 6 (Empirical-Bayes degrees of freedom).** Inverse-chi-square moderation raises the degrees of freedom from $m - 1$ to $d_{0,g} + m - 1$, reducing the small-$J$ heavy-tail power loss under multiple testing.

---

## 7. Computational Complexity and Memory

For a fixed source tested against $G$ candidates, the design $W \in \mathbb{R}^{N \times p}$ ($p = p_z + p_x$) and the per-sample Gram matrices $A_j$ are computed once and shared across genes.

- **Time:** forming $B_j$ and $\text{yy}_j$ costs $O(N p G)$; each of the $R$ permutations and the LOSO pass score every cell once ($O(N p G)$) and perform $J$ fits of cost $O(p^3 + p^2 G + |\tau|  n_\lambda  p  G)$ ($|\tau| = 5$, $n_\lambda = 20$). The total, $O\big((R + 1)(N p G + J |\tau| n_\lambda p G)\big)$, is linear in $N$ and $G$.
- **Memory (`gene_chunk`):** candidates are processed in blocks of `gene_chunk` columns (default `None` = one block in `run_pag`, `400` in `run_pag_anndata`); for sparse CSR/CSC input only the block's columns are densified. Peak memory is dominated by the dense block and its per-sample centered copy ($\approx 2 N \cdot$ `gene_chunk` doubles) plus the stored scores $u$ ($R \times m \times G$). Because $u$ is kept for all genes, $P_g$, $s_g^2$ and the EB moderation are computed once over all $G$ genes, so `T`, `p`, `df`, `psi`, `r2`, `r_proj`, `slope` and `d0` are bit-identical to the unchunked fit for any `gene_chunk`. `dir_corr` and `frac_*` use BLAS products over the block's columns and can differ at $\sim 10^{-15}$ unless `gene_chunk` is a multiple of 8 (OpenBLAS column blocking).

### Defaults

| Function | Parameter | Default |
|---|---|---|
| `run_pag` | `flex`, `state`, `within` | `True`, `True`, `True` |
| | `depth` | `"robust"` |
| | `n_orders`, `burn_in`, `seed` | `10`, `1`, `0` |
| | `eb_moderate`, `eb_robust`, `d0_max` | `True`, `True`, `25.0` |
| | `gamma_gcv` | `1.4` |
| | `gene_chunk` | `None` |
| `run_pag_anndata` | `depth`, `gene_chunk` | `"robust"`, `400` |
| `robust_depth` | `n_iter`, `max_genes`, `cell_chunk` | `8`, `3000`, `8192` |
| internal | $\tau$ grid, $\lambda$ grid, robust-EB level | $\lbrace 1, 4, 16, 64, 10^6\rbrace $, 20 points, $0.05$ |

---

## 8. Scope and Limitations

- **Excluded signals:** within-sample centering excludes associations driven only by inter-sample mean differences. Because $\Psi_g$ targets conditional mean shifts, purely higher-moment dependencies (e.g., a change in conditional variance with constant conditional mean) are not detected.
- **Weak purely linear signals:** the non-linear and interaction terms cost degrees of freedom relative to strictly linear tests when the true relationship is weak and linear in all contexts.
- **Strongly heteroskedastic nulls:** EB pooling improves small-sample power and controls the average false-positive rate across genes, but extreme gene-specific variance outliers can remain locally miscalibrated despite the upper-tail protection. When per-gene calibration matters more than small-$J$ power, use `eb_moderate=False`.
- **Small $J$:** with $m = J - b$ test steps, the smallest attainable $p$-values and hence BH $q$-values are bounded by the $t$ distribution with $\approx d_0 + m - 1$ degrees of freedom.
