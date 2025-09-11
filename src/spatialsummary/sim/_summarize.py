import os
from glob import glob
from typing import Optional, Set

import pandas as pd
import pcdl
import squidpy as sq
from anndata import AnnData
from tqdm.auto import tqdm

# Import your own refactored functions from other modules
from .. import gr
from .. import tl


def summarize_timestep(
    adata: AnnData,
    possible_nhoods: Optional[Set] = None,
) -> pd.DataFrame:
    """
    Run a suite of summary calculations on a single AnnData timepoint.

    This function serves as a pipeline to execute various spatial statistics
    calculations and combine them into a single-row summary DataFrame.

    Parameters
    ----------
    adata
        Annotated data object for a single time point. Requires spatial neighbors
        to be pre-computed with :func:`squidpy.gr.spatial_neighbors`.
    possible_nhoods
        A set of all possible neighborhood compositions that can be encountered
        across the entire simulation. If provided, neighborhood-based metrics
        like RCNs will be calculated. See :func:`spatialsf.tl.nhood.calculate_possible_nhoods`.

    Returns
    -------
    A :class:`pandas.DataFrame` containing all summary statistics, concatenated
    into a single row.
    """
    # List to hold all the resulting DataFrames
    stats_dfs = []

    # --- Run all calculations using copy=True to get DataFrames back ---

    # General tools (tl)
    stats_dfs.append(tl.cell_type_fractions(adata, copy=True))
    stats_dfs.append(tl.cell_type_density(adata, copy=True))

    # Graph-based metrics (gr)
    stats_dfs.append(gr.centrality(adata, copy=True))
    stats_dfs.append(gr.interaction_matrix(adata, copy=True))
    stats_dfs.append(gr.graph_density(adata, copy=True))
    stats_dfs.append(gr.moranI(adata, copy=True))

    # Neighborhood composition metrics (optional)
    # Note: Assumes you have a refactored `rcn_counts` in the `tl` module
    if possible_nhoods is not None:
        stats_dfs.append(tl.nhood.rcn_counts(adata, possible_nhoods, copy=True))

    # Concatenate all DataFrames along columns.
    # Since each df has one row, this joins them into a single wide row.
    summary_df = pd.concat(stats_dfs, axis=1)

    return summary_df


def summarize_simulation(
    sim_dir: str,
    config_fname: str = "config.xml",
    output_pattern: str = "output*.xml",
    write: bool = True,
    use_rcn: bool = False,
) -> pd.DataFrame:
    """
    Process all timepoints in a simulation directory and compute summary stats.

    This function iterates through all simulation output files, loads each as an
    AnnData object, computes a wide range of spatial statistics for each, and
    harmonizes the results into a single comprehensive DataFrame.

    It robustly handles cases where cell types (and thus columns in the summary)
    appear or disappear over the course of the simulation.

    Parameters
    ----------
    sim_dir
        Path to the simulation output directory.
    config_fname
        Name of the PhysiCell configuration XML file within `sim_dir`.
    output_pattern
        Glob pattern to find the simulation output XML files.
    write
        If ``True``, saves the final summary DataFrame to ``summary.csv``
        in the `sim_dir`.
    use_rcn
        If ``True``, calculates the computationally intensive Relative Cell
        Neighborhood (RCN) counts. This requires pre-calculating all
        possible neighborhoods.

    Returns
    -------
    A :class:`pandas.DataFrame` where each row represents a timepoint and each
    column is a spatial statistic.
    """
    config_path = os.path.join(sim_dir, config_fname)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    all_fnames = sorted(glob(os.path.join(sim_dir, output_pattern)))
    if not all_fnames:
        print(f"Warning: No output files found for pattern '{output_pattern}' in directory '{sim_dir}'.")
        return pd.DataFrame()

    all_timestep_summaries = []
    possible_nhoods = None

    # Pre-calculate possible neighborhoods if RCNs are requested
    if use_rcn:
        # These functions need to be imported from their new modules
        from ._io import extract_cell_types_from_xml
        from ..tl.nhood import calculate_possible_nhoods

        all_cell_types = extract_cell_types_from_xml(config_path)
        possible_nhoods = calculate_possible_nhoods(all_cell_types)

    print(f"Found {len(all_fnames)} timepoints to process...")
    for f in tqdm(all_fnames, desc="Summarizing simulation"):
        try:
            mcds = pcdl.TimeStep(f, settingxml=config_path, verbose=False, microenv=False)
            adat = mcds.get_anndata(values=2, scale="maxabs")

            # Basic preprocessing required by downstream functions
            if adat.n_obs == 0:
                print(f"Skipping empty timepoint: {os.path.basename(f)}")
                continue

            adat.obs["cell_type"] = adat.obs["cell_type"].astype("category")
            sq.gr.spatial_neighbors(adat)

            # Compute all stats for this timestep
            summary = summarize_timestep(adat, possible_nhoods=possible_nhoods)
            summary["time"] = mcds.get_time()
            all_timestep_summaries.append(summary)

        except Exception as e:
            print(f"Error processing file {os.path.basename(f)}: {e}")
            continue

    if not all_timestep_summaries:
        print("No timepoints were successfully processed.")
        return pd.DataFrame()

    # --- Robustly combine all timepoints ---
    # pd.concat handles differing columns by creating a union of all columns
    # and filling missing values with NaN.
    final_df = pd.concat(all_timestep_summaries, ignore_index=True)

    # Replace NaNs with 0, as a missing metric implies a value of zero.
    final_df = final_df.fillna(0)
    
    # Reorder columns to have 'time' first for better readability
    if 'time' in final_df.columns:
        cols = ['time'] + [col for col in final_df.columns if col != 'time']
        final_df = final_df[cols]

    if write:
        output_path = os.path.join(sim_dir, "summary.csv")
        final_df.to_csv(output_path, index=False)
        print(f"Summary saved to {output_path}")

    return final_df