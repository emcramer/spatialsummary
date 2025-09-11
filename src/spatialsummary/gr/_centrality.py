from typing import Optional
import itertools
import pandas as pd
import squidpy as sq
from anndata import AnnData

def centrality(
    adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Calculate centrality scores for each cluster.

    Wrapper around :func:`squidpy.gr.centrality_scores`.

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
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the scores.
    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_centrality']`` - the centrality scores.
    """
    centrality_scores = sq.gr.centrality_scores(adata, cluster_key=cluster_key, copy=True)
    values = centrality_scores.to_numpy().ravel()
    cell_types = list(centrality_scores.index)
    measures = list(centrality_scores.columns)
    
    cnames = ["_".join(item) for item in itertools.product(cell_types, measures)]
    df = pd.DataFrame([values], columns=cnames)
    
    if copy:
        return df

    adata.uns[f'{cluster_key}_centrality'] = df