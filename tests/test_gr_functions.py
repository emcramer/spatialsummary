import pytest
import numpy as np
import pandas as pd
import spatialsummary as sf

def test_graph_density(small_adata):
    """Test graph_density calculation."""
    # Our small_adata has 4 nodes. A fully connected graph would have
    # 4 * (4-1) / 2 = 6 edges.
    # The spatial_neighbors graph from squidpy with default settings
    # connects [0,1], [0,2], [1,3], [2,3] -> 4 edges.
    # The networkx graph is undirected, so 4 edges.
    # The number of potential edges in an undirected graph is n*(n-1)/2 = 6.
    # Density = num_edges / potential_edges = 4 / 6 = 0.666...
    
    density_df = sf.gr.graph_density(small_adata, copy=True)
    
    assert 'graph_density' in density_df.columns
    assert np.isclose(density_df['graph_density'].iloc[0], 4.0 / 6.0)

def test_moranI(small_adata):
    """Test Moran's I calculation."""
    # We don't need to check the exact value (it's complex),
    # but we should check the output format and that it runs without error.
    moran_df = sf.gr.moranI(small_adata, cluster_key="cell_type", copy=True)
    
    assert isinstance(moran_df, pd.DataFrame)
    assert moran_df.shape == (1, 1)
    assert 'moranI' in moran_df.columns
    assert pd.api.types.is_float_dtype(moran_df['moranI'])

def test_centrality(small_adata):
    """Test centrality calculation."""
    # Expected columns: <cell_type>_<centrality_measure>
    # Cell types: A, B
    # Squidpy measures: degree_centrality, closeness_centrality, betweenness_centrality
    # Expected columns = 2 * 3 = 6
    
    centrality_df = sf.gr.centrality(small_adata, cluster_key="cell_type", copy=True)
    
    assert isinstance(centrality_df, pd.DataFrame)
    assert centrality_df.shape[0] == 1
    assert centrality_df.shape[1] == 6
    
    expected_cols = [
        "A_degree_centrality", "A_closeness_centrality", "A_betweenness_centrality",
        "B_degree_centrality", "B_closeness_centrality", "B_betweenness_centrality",
    ]
    # Check if all expected columns are present
    assert all(col in centrality_df.columns for col in expected_cols)