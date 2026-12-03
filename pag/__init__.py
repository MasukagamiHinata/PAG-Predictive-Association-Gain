from pag.core import robust_depth, run_pag

__version__ = "0.1.0"
__all__ = ["robust_depth", "run_pag", "run_pag_anndata", "__version__"]


def __getattr__(name):
    # pandas is only needed for the AnnData entry point
    if name == "run_pag_anndata":
        from pag.anndata import run_pag_anndata
        return run_pag_anndata
    raise AttributeError(f"module 'pag' has no attribute {name!r}")
