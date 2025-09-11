from typing import Optional
import pandas as pd
import scipy as sp
from anndata import AnnData

def rcn(adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False
) -> Optional[pd.DataFrame]:
  """
  Calculate Recurrent Cell Neighborhoods.
  """
  pass