import pytest
import numpy as np
import pandas as pd
import anndata as ad
import squidpy as sq

@pytest.fixture
def small_adata():
    """
    Creates a small, predictable AnnData object for testing.
    - 4 cells: two 'A', two 'B'
    - Known spatial coordinates
    """
    obs = pd.DataFrame({
        "cell_type": pd.Categorical(["A", "A", "B", "B"])
    })
    spatial = np.array([
        [0, 0],   # A
        [0, 1],   # A
        [1, 0],   # B
        [1, 1],   # B
    ])
    adata = ad.AnnData(obs=obs, obsm={"spatial": spatial})

    # Pre-calculate spatial neighbors, as many functions require it
    sq.gr.spatial_neighbors(adata)
    
    return adata