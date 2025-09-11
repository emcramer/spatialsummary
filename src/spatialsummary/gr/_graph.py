from typing import Optional, Union

import networkx as nx
import pandas as pd
import scipy
import squidpy as sq
from anndata import AnnData


def _generate_graph(adata: AnnData) -> nx.Graph:
    """Generate a NetworkX graph from spatial connectivities."""
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError(
            "Spatial graph not found. Please run `squidpy.gr.spatial_neighbors` first."
        )
    graph = adata.obsp["spatial_connectivities"]
    return nx.from_scipy_sparse_array(graph)


def _calculate_graph_density(
    graph: Union[nx.Graph, scipy.sparse.csr_matrix]
) -> float:
    """Calculate the density of a graph."""
    if isinstance(graph, scipy.sparse.csr_matrix):
        graph = nx.from_scipy_sparse_array(graph)

    # nx.density is the canonical way to calculate this
    return nx.density(graph)


def graph_density(
    adata: AnnData,
    copy: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Calculate the density of the spatial graph.

    Graph density is the ratio of the number of actual edges to the number of
    potential edges in the graph. It is a measure of graph connectivity.

    A spatial graph must be pre-computed with :func:`squidpy.gr.spatial_neighbors`.

    Parameters
    ----------
    adata
        Annotated data object.
    copy
        If ``True``, return the result, otherwise save it to the ``adata`` object.

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the graph density.
    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['graph_density']`` - the graph density value.
    """
    graph = _generate_graph(adata)
    density = _calculate_graph_density(graph)
    df = pd.DataFrame({"graph_density": density}, index=[0])

    if copy:
        return df

    adata.uns["graph_density"] = df


def moranI(
    adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False,
    **kwargs,
) -> Optional[pd.DataFrame]:
    """
    Calculate Moran's I spatial autocorrelation statistic.

    This function calculates Moran's I for the categorical cell type labels,
    assessing the degree of spatial clustering of cell types.

    A spatial graph must be pre-computed with :func:`squidpy.gr.spatial_neighbors`.

    Parameters
    ----------
    adata
        Annotated data object.
    cluster_key
        Key in :attr:`anndata.AnnData.obs` where clustering is stored.
    copy
        If ``True``, return the result, otherwise save it to the ``adata`` object.
    kwargs
        Additional keyword arguments to pass to :func:`squidpy.gr.spatial_autocorr`.

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the Moran's I statistic.
    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['moranI']`` - the Moran's I value.
    """
    # Use a temporary column for integer-encoded labels
    temp_col = f"{cluster_key}_int"
    labels, _ = pd.factorize(adata.obs[cluster_key])
    adata.obs[temp_col] = labels

    # Calculate Moran's I using squidpy
    sq.gr.spatial_autocorr(adata, attr="obs", genes=temp_col, **kwargs)

    # Extract the result from adata.uns and format it
    df = adata.uns["spatial_autocorr_obs"]
    moran_i_value = df.loc[temp_col, "I"]
    retdf = pd.DataFrame({"moranI": [moran_i_value]})

    # Clean up temporary data
    del adata.obs[temp_col]
    del adata.uns["spatial_autocorr_obs"]

    if copy:
        return retdf

    adata.uns["moranI"] = retdf