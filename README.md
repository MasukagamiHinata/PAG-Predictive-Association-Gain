# PAG (Predictive Association Gain)

PAG tests whether the expression of a source gene (e.g. a transcription factor) predicts the expression of candidate genes in single-cell counts from several biological samples.
For each candidate, a flexible source response (linear, non-linear and cell-type/time context terms) is fitted by hierarchical ridge regression after adjusting for depth, cell type and time, and is scored on held-out samples in sequential order.
The per-sample scores give a one-sided t statistic with empirical-Bayes variance moderation across candidates, a leave-one-sample-out effect size, and a decomposition of the fitted response into linear, non-linear and context parts.

See [METHODS.md](METHODS.md) for the statistical specification.

## Installation

```bash
pip install -e .              # numpy, scipy
pip install -e ".[anndata]"   # adds anndata, pandas for run_pag_anndata
```

## Quickstart

AnnData with raw counts in `adata.X` (dense or scipy.sparse):

```python
from pag import run_pag_anndata

res = run_pag_anndata(adata, source_gene="AT1G71930", sample_key="sample",
                      celltype_key="celltype", time_key="pseudotime")
res.sort_values("p").head()
```

Arrays:

```python
from pag import robust_depth, run_pag

data = dict(counts=C,          # cells x genes counts, numpy or scipy.sparse
            src=0,             # source column
            cand=cand_cols,    # candidate columns
            sample=sample,     # biological sample per cell
            celltype=celltype, # optional: cell type per cell
            t_obs=t)           # optional: stage covariate per cell, not derived from the tested genes
d = robust_depth(C, 0)         # optional: compute once and reuse; cell_chunk bounds memory
out = run_pag(data, depth=d, gene_chunk=400)
```

`depth` is `"robust"` (default), `"excl"` (library size without the source), `"total"`, or a positive per-cell array.
`gene_chunk` bounds memory by processing candidates in blocks; use a multiple of 8 for results bit-identical to `gene_chunk=None`.
Cell type and time are each optional: the covariates present are adjusted for (`celltype_key` / `time_key` in `run_pag_anndata`). With neither, or with `run_pag(data, state=False)`, state confounding is not adjusted.

## Output columns

| Column | Description |
|---|---|
| `T` | t statistic, mean over sample orders |
| `p` | one-sided p-value (positive predictive association) |
| `q_bh` | Benjamini-Hochberg q-value over tested candidates (`run_pag_anndata` only) |
| `r_proj` | leave-one-sample-out correlation between the residual and the predicted response |
| `psi`, `r2` | leave-one-sample-out explained variance, absolute and relative to the residual variance |
| `dir_corr` | correlation of the predicted response with the linear source term (sign = direction) |
| `frac_lin`, `frac_nonlin`, `frac_context` | shares of the predicted response that are linear, non-linear, and cell-type/time context |
| `response_type` | `linear+` / `linear-` (`frac_lin` >= 0.5, by sign of `dir_corr`), `nonlinear`, `context`, or `mixed` |

`run_pag` returns these arrays (except `q_bh`, `response_type`) in a dict, plus `df` (moderated degrees of freedom), `slope`, `m` (scored samples per order) and `d0` (prior degrees of freedom).
