def interaction_matrix(
    adata: AnnData,
    cluster_key: str = "cell_type",
    copy: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Calculates interaction scores for each cluster and normalizes them to cluster population.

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
    im = sq.gr.interaction_matrix(adata, cluster_key=cluster_key, copy=True)
    cell_types = list(adata.obs[cluster_key].cat.categories)
    cell_type_counts = adata.obs[cluster_key].value_counts(sort=False).to_dict()  # Get counts for all cell types

    normalized_im = im.copy()  # Create a copy to avoid modifying the original

    # Normalize by cell type counts
    for i, ct_i in enumerate(cell_types):
        for j, ct_j in enumerate(cell_types):
            interaction_count = im[i, j]  # Get interaction count
            count_i = cell_type_counts.get(ct_i, 0) # get the count for the cell types, or return 0 if they are missing
            count_j = cell_type_counts.get(ct_j, 0)
            if (count_i * count_j) == 0: # check if one or both cell types are missing (then we don't normalize)
                continue
            else:
                normalized_im[i, j] = interaction_count / (count_i * count_j) # Normalize based on both cell type counts

    values = normalized_im.ravel() # Flatten the normalized matrix.

    cnames = ["im_" + "_".join(x) for x in itertools.product(cell_types, cell_types)]
    df = pd.DataFrame([values], columns=cnames) # Create the dataframe for the interaction matrix.

    if copy:
        return df
      
    adata.uns[cluster_key + '_interactions'] = df # Store in adata.uns
    