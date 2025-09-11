from typing import Optional
import pandas as pd
import scipy as sp
from anndata import AnnData

def cell_type_fractions(
    adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False
) -> Optional[pd.DataFrame]:
    """
    Calculate the percentage of each cell type.

    Parameters
    ----------
    adata
        Annotated data object.
    cluster_key
        Key in :attr:`anndata.AnnData.obs` where clustering is stored.
    copy
        If ``True``, return the result, otherwise save it to the ``adata`` object.

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the fractions.
    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_fractions']`` - the cell type fractions.
    """
    cnames = list(adata.obs[cluster_key].value_counts(normalize=True).index)
    values = (adata.obs[cluster_key].value_counts(normalize=True)).values
    df = pd.DataFrame([values], columns=cnames)

    if copy:
        return df
    
    adata.uns[f'{cluster_key}_fractions'] = df

def cell_type_density(
    adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False
) -> Optional[pd.DataFrame]:
    """
    Calculate the density of each cell type (cells per unit area).

    The area is calculated using the convex hull of the spatial coordinates.

    Parameters
    ----------
    adata
        Annotated data object. Must have ``.obsm['spatial']``.
    cluster_key
        Key in :attr:`anndata.AnnData.obs` where clustering is stored.
    copy
        If ``True``, return the result, otherwise save it to the ``adata`` object.

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the densities.
    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_density']`` - the cell type densities.
    """
    hull = sp.spatial.ConvexHull(adata.obsm['spatial'])
    df = pd.DataFrame(adata.obs[cluster_key].value_counts() / hull.area).T
    df = df.add_suffix("_density")
    
    if copy:
        return df

    adata.uns[f'{cluster_key}_density'] = df