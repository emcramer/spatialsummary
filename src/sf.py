import os, glob, itertools, tempfile
import pcdl
import scipy
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import squidpy as sq
import skimage as ski
import networkx as nx
import matplotlib.pyplot as plt
from typing import Optional, Union
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns
import scipy as sp
from pathlib import Path
from glob import glob
from tqdm import tqdm
import xml.etree.ElementTree as ET
from collections import Counter

def calc_centrality(x):
    values = sq.gr.centrality_scores(x, cluster_key = "cell_type", copy = True).to_numpy().ravel()
    cell_types = list(sq.gr.centrality_scores(x, cluster_key = "cell_type", copy = True).index)
    measures = list(sq.gr.centrality_scores(x, cluster_key = "cell_type", copy = True).columns)
    cnames = ["_".join(item) for item in itertools.product(cell_types, measures)]
    df = pd.DataFrame([values], columns = cnames)
    x.uns['cell_type_centrality'] = df
    return(df)

def calc_im(adata, cluster_key="cell_type"):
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

    adata.uns[cluster_key + '_interactions'] = df # Store in adata.uns
    return df

def calc_perc_celltype(x):
    cnames = list(x.obs['cell_type'].value_counts(normalize=True).index)
    values = (x.obs['cell_type'].value_counts(normalize=True) * 100).values
    df = pd.DataFrame([values], columns=cnames)
    x.uns['cell_type_percentage'] = df 
    return(df)

def _generate_graph(adata):
    graph = adata.obsp['spatial_connectivities']
    graph = nx.from_scipy_sparse_array(graph)
    return graph

def _calculate_graph_density(graph: Union[nx.Graph, scipy.sparse._csr.csr_matrix]) -> float:
    """
    Calculates a density metric for a graph.
    """
    if isinstance(graph, scipy.sparse._csr.csr_matrix):
        graph = nx.from_scipy_sparse_array(graph)
    
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    
    if num_nodes > 1:
        # Example density calculation
        density = num_edges / (num_nodes * (num_nodes - 1))
    else:
        density = 0

    return density

def calc_graph_density(adata):
    gd = _calculate_graph_density(_generate_graph(adata))
    return pd.DataFrame({'graph_density':gd}, index=[0])

def calc_moranI(adata, **kwargs):
    opts = {'seed':123}
    opts.update(kwargs)
    labels, levels = pd.factorize(adata.obs['cell_type'])
    adata.obs['cell_type_int'] = labels
    df = sq.gr.spatial_autocorr(adata, attr='obs', genes='cell_type_int', copy=True, **kwargs)
    retdf = df['I'].copy().reset_index().drop(['index'], axis=1)
    retdf = retdf.rename(columns={'I':'moranI'})
    return retdf

def calc_cell_type_density(adata, **kwargs):
    """
    Returns the density of each cell type in terms of number of cells per pixel of tissue area.
    """
    opts = {
        'plot': False,
        'return_hull': False,
    }
    opts.update(kwargs)
    hull = sp.spatial.ConvexHull(adata.obsm['spatial'])
    df = pd.DataFrame(adata.obs['cell_type'].value_counts()/hull.area).T # transpose to get cell types to be columns
    df = df.add_suffix("_density")
    df.index.names = ['Cell Type Density']
    if opts['plot']:
        points = adata.obsm['spatial']
        plt.plot(points[:,0], points[:,1], 'o')
        plt.plot(points[hull.vertices,0], points[hull.vertices,1], 'r--', lw=2)
        plt.plot(points[hull.vertices[0],0], points[hull.vertices[0],1], 'ro')
        plt.show()
        plt.close()
    if opts['return_hull']:
        return df, hull
    return df

def extract_cell_types(xml_file):
    """
    Extracts the distinct cell types from a PhysiCell settings XML file.

    Args:
        xml_file (str): Path to the PhysiCell settings XML file.

    Returns:
        list: A list of distinct cell type names.
    """

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        cell_types = set()  # Use a set to ensure distinct values

        for cell_def in root.findall('.//cell_definition'):
            cell_type = cell_def.get('name')
            if cell_type:  # Check if the name attribute exists
                cell_types.add(cell_type)

        return list(cell_types)

    except FileNotFoundError:
        print(f"Error: File not found: {xml_file}")
        return []
    except ET.ParseError:
        print(f"Error: Could not parse XML file: {xml_file}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return []

def calc_possible_nhoods(cell_types):
    possible_neighborhoods = set()
    combos = itertools.combinations_with_replacement(cell_types, 6)
    for c in combos:
        nh = frozenset(tuple(sorted(Counter(c).items(), key=lambda x: x[0])))
        possible_neighborhoods.add(nh)
    possible_neighborhoods_sorted = sorted(list(possible_neighborhoods))
    return possible_neighborhoods_sorted

def count_unique_counters(counters):
    """
    Counts the occurrences of each unique Counter object in a list.

    Args:
        counters (list of Counter): A list of Counter objects.

    Returns:
        Counter: A Counter object where keys are unique Counter objects
                 (represented as tuples) and values are the counts of their
                 occurrences in the input list.
    """

    # Convert each Counter to a tuple of sorted (key, value) pairs
    # to make them hashable and comparable.
    hashable_counters = [tuple(sorted(c.items())) for c in counters]

    # Use a Counter to count the occurrences of each unique tuple
    counts = Counter(hashable_counters)

    return counts

def six_nearest_neighbors(tri, points, target_point_index):
    """
    Finds the six nearest neighbor points for a given point in a Delaunay triangulation.

    Args:
        tri (scipy.spatial.Delaunay): The Delaunay triangulation object.
        points (np.ndarray): A NumPy array of shape (n, 2) representing the points.
        target_point_index (int): The index of the point for which to find neighbors.

    Returns:
        list: A list of indices representing the six nearest neighbor points,
              sorted by distance from the target point. Returns as many neighbors
              as it can find if fewer than six are available. Returns an empty list
              if the target point index is invalid.
    """

    if target_point_index < 0 or target_point_index >= len(points):
        print("Error: Invalid target point index.")
        return []

    target_point = points[target_point_index]
    distances = np.sqrt(np.sum((points - target_point)**2, axis=1))

    # Find the indices of the points sorted by distance
    nearest_indices = np.argsort(distances)

    # Exclude the target point itself from the neighbors
    nearest_indices = nearest_indices[nearest_indices != target_point_index]

    # Take the six nearest neighbors
    six_nearest = nearest_indices[:6].tolist() #convert to a list

    return six_nearest

def get_neighborhood_compositions(adata, tri, data_points):
    neighbors = [None] * len(data_points)
    for i, point in enumerate(data_points):
        neighbor_idxs = six_nearest_neighbors(tri, data_points, i)
        neighbors[i] = Counter(adata.obs['cell_type'].iloc[neighbor_idxs])
    return neighbors

def calc_ts_rcns(adata, possible_neighborhoods):
    data_points = adata.obsm['spatial']
    tri = sp.spatial.Delaunay(data_points)
    nhood_compositions = get_neighborhood_compositions(adata, tri, data_points)
    unique_nhood_compositions = count_unique_counters(nhood_compositions)

    possible_neighborhoods_str = [str(s) for s in possible_neighborhoods]
    nhoods_sparse_df = pd.DataFrame(np.zeros((1, len(possible_neighborhoods))), columns = possible_neighborhoods_str)
    nhoods_sparse_df = nhoods_sparse_df.rename_axis(index=None)

    nhood_counts = np.array([v for k, v in dict(unique_nhood_compositions).items()])
    nhood_names = [str(k) for k,v in dict(unique_nhood_compositions).items()]

    for i, name in enumerate(nhood_names):
        nhoods_sparse_df[name] = nhood_counts[i]

    return nhoods_sparse_df.reset_index(drop=True)

def append_dataframes_with_zeros(dataframes):
    # Step 1: Identify all unique columns across all dataframes
    all_columns = set()
    for df in dataframes:
        all_columns.update(df.columns)

    # Convert the set of all columns to a sorted list
    all_columns = sorted(all_columns)
    n_columns = len(all_columns)
    print(n_columns)

    # Step 2: Create a list to store modified dataframes
    modified_dfs = []

    for df in dataframes:
        # Step 3: Create a DataFrame with all columns filled with zeros
        df_with_all_columns = pd.DataFrame(np.zeros((1, n_columns)), columns=all_columns)
        
        # Step 4: Update the DataFrame with the original data
        for col in df.columns:
            df_with_all_columns[col] = df[col]
        
        # Step 5: Add the modified DataFrame to the list
        modified_dfs.append(df_with_all_columns)
    
    # Step 6: Concatenate all modified dataframes into a single dataframe
    result_df = pd.concat(modified_dfs, ignore_index=True)

    return result_df

def concat_and_pad_dfs(dfs):
    n_dfs = len(dfs)
    all_cols = set()
    for d, df in enumerate(dfs):
        all_cols.update(df.columns)
    all_cols = sorted(list(all_cols))
    n_cols = len(all_cols)
    default = np.zeros((n_dfs, n_cols))
    default_df = pd.DataFrame(
        default,
        columns = all_cols
    )
    for i, df in enumerate(dfs):
        for c, col in enumerate(df.columns):
            df_reset = df.reset_index(drop=True)
            for r, row in df.iterrows():
                default_df.loc[default_df.index[i], c] = float(df_reset.loc[df_reset.index[r], c])
    return default_df

def summarize_timestep_wrcn(adata, possible_nhoods):
    functions_list = [calc_perc_celltype, calc_moranI, calc_graph_density, calc_im, calc_centrality, calc_cell_type_density]
    stats = []
    for foo in functions_list:
        stats.append(foo(adata))
    # need to do the RCNs separately
    rcns = calc_ts_rcns(adata, possible_nhoods)  
    stats.append(rcns)
    for d in stats:
      d.index = [1]
    column_names = []
    for d in stats:
      [column_names.append(col) for col in d.columns.values]
    stat_arrs = [d.to_numpy() for d in stats]
    timestep_summary = pd.DataFrame(np.hstack(stat_arrs), columns = column_names)
    return timestep_summary

def summarize_timestep(adata):
    functions_list = [calc_perc_celltype, calc_moranI, calc_graph_density, calc_im, calc_centrality, calc_cell_type_density]
    stats = []
    for foo in functions_list:
        stats.append(foo(adata))
    timestep_summary = pd.concat(stats, axis=1)
    return timestep_summary

def summarize_simulation(sim_dir, write=True):
    all_timestep_output_fnames = sorted(glob(f"{sim_dir}/output*.xml"))  
    all_timestep_stats = [None]*len(all_timestep_output_fnames)
    for i, f in enumerate(tqdm(all_timestep_output_fnames)):
        mcds = pcdl.TimeStep(f, settingxml = 'config.xml', verbose=False, physiboss=False, microenv=False, graph=False)
        adat= mcds.get_anndata(values=2, scale='maxabs')
        adat.obs['cell_type'] = adat.obs['cell_type'].astype("category")
        sq.gr.spatial_neighbors(adat)
        summary = summarize_timestep(adat)
        summary['time_step'] = mcds.get_time()
        all_timestep_stats[i] = summary
    #df = concat_and_pad_dfs(all_timestep_stats)
    df = append_dataframes_with_zeros(all_timestep_stats)
    if write: df.to_csv(os.path.join(sim_dir, "summary.csv"), index=False)
    return df
  
def summarize_simulation2(sim_dir, write=True):
    all_timestep_output_fnames = sorted(glob(f"{sim_dir}/output*.xml"))
    all_cell_types = extract_cell_types(os.path.join(sim_dir, "config.xml"))
    possible_nhoods = calc_possible_nhoods(all_cell_types)
    all_timestep_stats = [] #[None]*len(all_timestep_output_fnames)
    for i, f in enumerate(tqdm(all_timestep_output_fnames)):
        mcds = pcdl.TimeStep(f, settingxml = 'config.xml', verbose=False, physiboss=False, microenv=False, graph=False)
        adat = mcds.get_anndata(values=2, scale='maxabs')
        adat.obs['cell_type'] = adat.obs['cell_type'].astype("category")
        sq.gr.spatial_neighbors(adat)
        all_timestep_stats.append(summarize_timestep(adat, possible_nhoods))
    #df = append_dataframes_with_zeros(all_timestep_stats)
    df = concat_and_pad_dfs(all_timestep_stats)
    if write: df.to_csv(os.path.join(sim_dir, "summary.csv"), index=False)
    return df