import pytest
import numpy as np
import pandas as pd
import anndata as ad
import spatialsummary as sf

@pytest.fixture
def adata_empty():
    """Fixture for an AnnData object with zero cells."""
    return ad.AnnData()

@pytest.fixture
def adata_one_cell():
    """Fixture for an AnnData object with a single cell."""
    obs = pd.DataFrame({"cell_type": pd.Categorical(["A"])})
    spatial = np.array([[0, 0]])
    return ad.AnnData(obs=obs, obsm={"spatial": spatial})

@pytest.fixture
def adata_no_graph():
    """Fixture for an AnnData object without a spatial graph."""
    obs = pd.DataFrame({"cell_type": pd.Categorical(["A", "B"])})
    spatial = np.array([[0, 0], [1, 1]])
    return ad.AnnData(obs=obs, obsm={"spatial": spatial})

# --- Test Functions with Empty AnnData ---

def test_empty_adata_fractions(adata_empty):
    """Test that cell_type_fractions handles empty adata."""
    # This should ideally return an empty DataFrame
    df = sf.tl.cell_type_fractions(adata_empty, copy=True)
    assert df.empty
    assert df.shape == (1, 0)

def test_empty_adata_density(adata_empty):
    """Test that cell_type_density fails gracefully with empty adata."""
    # ConvexHull will raise a QhullError, so the function should raise an error.
    with pytest.raises(Exception):
         sf.tl.cell_type_density(adata_empty, copy=True)

# --- Test Functions with a Single Cell ---

def test_one_cell_fractions(adata_one_cell):
    """Test fractions with a single cell."""
    df = sf.tl.cell_type_fractions(adata_one_cell, copy=True)
    assert np.isclose(df['A'].iloc[0], 1.0)

def test_one_cell_density(adata_one_cell):
    """Test that density fails gracefully with a single cell (no area)."""
    with pytest.raises(Exception): # ConvexHull fails with < 3 points
        sf.tl.cell_type_density(adata_one_cell, copy=True)

def test_one_cell_graph_density(adata_one_cell):
    """Graph functions should fail if spatial_neighbors isn't run."""
    # Note: sq.gr.spatial_neighbors would fail on 1 cell, so we can't run it.
    with pytest.raises(KeyError, match="Spatial graph not found"):
        sf.gr.graph_density(adata_one_cell, copy=True)

# --- Test Functions That Require a Graph ---

def test_missing_graph_raises_error(adata_no_graph):
    """Test that functions requiring a graph raise a specific error."""
    with pytest.raises(KeyError, match="Spatial graph not found"):
        sf.gr.graph_density(adata_no_graph, copy=True)
        
    # squidpy raises a different error for centrality if graph is missing
    with pytest.raises(KeyError, match="Connectivities"):
        sf.gr.centrality(adata_no_graph, copy=True)