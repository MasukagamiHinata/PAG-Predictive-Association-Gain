import numpy as np
import pandas as pd
from scipy import sparse, stats

from pag.core import run_pag

COLUMNS = ["T", "p", "q_bh", "r_proj", "psi", "r2", "dir_corr", "frac_lin", "frac_nonlin", "frac_context",
           "response_type"]


def _response_type(frac_lin, frac_nonlin, frac_context, dir_corr):
    t = np.full(len(frac_lin), "mixed", dtype=object)
    t[frac_context >= 0.5] = "context"
    t[frac_nonlin >= 0.5] = "nonlinear"
    lin = frac_lin >= 0.5
    t[lin] = np.where(dir_corr[lin] > 0, "linear+", "linear-")
    t[np.isnan(frac_lin)] = None
    return t


def run_pag_anndata(adata, source_gene, sample_key, celltype_key=None, time_key=None,
                    candidate_genes=None, layer=None, depth="robust", gene_chunk=400, **kwargs):
    """Run PAG of source_gene against candidate genes on raw counts in adata.X or adata.layers[layer].

    State adjustment (cell type and time) needs both celltype_key and time_key; with neither, state=False.
    Candidates with zero total count are not tested and get NaN rows; q_bh is BH over tested candidates.
    kwargs are passed to run_pag. Returns a DataFrame indexed by candidate gene.
    """
    if (celltype_key is None) != (time_key is None):
        raise ValueError("give both celltype_key and time_key, or neither")
    M = adata.layers[layer] if layer is not None else adata.X
    if not (sparse.issparse(M) or isinstance(M, np.ndarray)):
        raise TypeError("counts must be a numpy array or scipy.sparse matrix")
    names = pd.Index(adata.var_names)
    src = names.get_loc(source_gene)
    genes = names.drop(source_gene) if candidate_genes is None else pd.Index(candidate_genes)
    if source_gene in genes:
        genes = genes.drop(source_gene)
    cols = names.get_indexer(genes)
    if (cols < 0).any():
        raise KeyError(f"not in var_names: {list(genes[cols < 0][:5])}")

    tested = np.asarray(M.sum(0)).ravel()[cols] > 0
    obs = adata.obs
    data = dict(counts=M, src=src, cand=cols[tested], sample=obs[sample_key].to_numpy())
    state = celltype_key is not None
    if state:
        t = obs[time_key].to_numpy(dtype=float)
        if np.isnan(t).any():
            raise ValueError(f"NaN in obs[{time_key!r}]")
        data.update(celltype=obs[celltype_key].astype(str).to_numpy(), t_obs=t)
    o = run_pag(data, state=state, depth=depth, gene_chunk=gene_chunk, **kwargs)

    df = pd.DataFrame(np.nan, index=genes, columns=COLUMNS[:-1])
    for k in COLUMNS[:-1]:
        if k != "q_bh":
            df.loc[tested, k] = o[k]
    df.loc[tested, "q_bh"] = stats.false_discovery_control(o["p"])
    df["response_type"] = None
    df.loc[tested, "response_type"] = _response_type(o["frac_lin"], o["frac_nonlin"], o["frac_context"],
                                                     o["dir_corr"])
    df.attrs.update(m=o["m"], d0=o["d0"], n_tested=int(tested.sum()))
    return df[COLUMNS]
