import numpy as np
import pandas as pd
import spatialsummary as sf

# The `small_adata` argument tells pytest to run the fixture
# and pass the result (the AnnData object) to this test function.
def test_cell_type_fractions(small_adata):
    """Test the cell_type_fractions function."""
    # Test the `copy=True` mode
    fractions_df = sf.tl.cell_type_fractions(small_adata, copy=True)
    
    assert isinstance(fractions_df, pd.DataFrame)
    assert fractions_df.shape == (1, 2) # 1 row, 2 cell types
    # Use np.isclose for floating point comparisons
    assert np.isclose(fractions_df['A'].iloc[0], 0.5)
    assert np.isclose(fractions_df['B'].iloc[0], 0.5)
    assert 'cell_type_fractions' not in small_adata.uns # Should not modify original

    # Test the in-place mode (copy=False)
    result = sf.tl.cell_type_fractions(small_adata, copy=False)
    
    assert result is None # In-place functions should return None
    assert 'cell_type_fractions' in small_adata.uns
    stored_df = small_adata.uns['cell_type_fractions']
    assert np.isclose(stored_df['A'].iloc[0], 0.5)

def test_cell_type_density(small_adata):
    """Test the cell_type_density function."""
    # For our 2x2 square, the convex hull area is 1.0
    # We have 2 cells of type 'A' and 2 of type 'B'.
    # Expected density for each is 2 cells / 1.0 area = 2.0
    
    density_df = sf.tl.cell_type_density(small_adata, copy=True)
    
    assert isinstance(density_df, pd.DataFrame)
    assert 'A_density' in density_df.columns
    assert 'B_density' in density_df.columns
    assert np.isclose(density_df['A_density'].iloc[0], 2.0)
    assert np.isclose(density_df['B_density'].iloc[0], 2.0)