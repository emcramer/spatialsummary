import os
import pandas as pd
import spatialsummary as sf

# --- Some mock XML content for our fake simulation files ---
# (This is simplified for the test)
CONFIG_XML = """
<PhysiCell_settings>
    <cell_definitions>
        <cell_definition name="A" />
        <cell_definition name="B" />
    </cell_definitions>
</PhysiCell_settings>
"""

OUTPUT_XML_T0 = """
<MultiCellDS>
    <cellular_information>
        <cell_populations>
            <cell_population type="individual">
                <cell ID="0"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0" y="0" z="0"/></state></cell>
                <cell ID="1"><phenotype><cell_type>B</cell_type></phenotype><state><position x="1" y="1" z="0"/></state></cell>
            </cell_population>
        </cell_populations>
    </cellular_information>
    <metadata><current_time>0</current_time></metadata>
</MultiCellDS>
"""

OUTPUT_XML_T1 = """
<MultiCellDS>
    <cellular_information>
        <cell_populations>
            <cell_population type="individual">
                <cell ID="0"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0.1" y="0.1" z="0"/></state></cell>
                <cell ID="1"><phenotype><cell_type>B</cell_type></phenotype><state><position x="1.1" y="1.1" z="0"/></state></cell>
                <cell ID="2"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0" y="1" z="0"/></state></cell>
            </cell_population>
        </cell_populations>
    </cellular_information>
    <metadata><current_time>60</current_time></metadata>
</MultiCellDS>
"""

# The tmp_path fixture provides a temporary directory path object
def test_summarize_simulation(tmp_path):
    """Test the full summarize_simulation workflow."""
    # Arrange: Create a fake simulation directory structure
    sim_dir = tmp_path / "sim_01"
    sim_dir.mkdir()
    
    (sim_dir / "config.xml").write_text(CONFIG_XML)
    (sim_dir / "output00000000.xml").write_text(OUTPUT_XML_T0)
    (sim_dir / "output00000001.xml").write_text(OUTPUT_XML_T1)
    
    # Act: Run the main summarization function
    summary_df = sf.sim.summarize_simulation(str(sim_dir), write=True)

    # Assert: Check the output
    # 1. Check the returned DataFrame
    assert isinstance(summary_df, pd.DataFrame)
    assert summary_df.shape[0] == 2  # 2 timepoints = 2 rows
    assert 'time' in summary_df.columns
    assert list(summary_df['time']) == [0, 60]
    assert 'A' in summary_df.columns # Check a fraction column was created
    assert 'moranI' in summary_df.columns # Check a graph metric column was created

    # 2. Check that the file was written correctly
    output_file = sim_dir / "summary.csv"
    assert output_file.exists()
    
    # 3. Read the CSV and verify its contents
    written_df = pd.read_csv(output_file)
    assert written_df.shape[0] == 2
    assert written_df['time'].iloc[1] == 60

def test_summarize_simulation_empty_dir(tmp_path):
    """Test that summarize_simulation handles a directory with no output files."""
    sim_dir = tmp_path / "empty_sim"
    sim_dir.mkdir()
    
    # Create the config file, but no output files
    (sim_dir / "config.xml").write_text(CONFIG_XML)
    
    # Should run without error and return an empty DataFrame
    summary_df = sf.sim.summarize_simulation(str(sim_dir), write=False)
    
    assert isinstance(summary_df, pd.DataFrame)
    assert summary_df.empty

def test_summarize_simulation_missing_config(tmp_path):
    """Test that summarize_simulation raises an error if config is missing."""
    sim_dir = tmp_path / "no_config_sim"
    sim_dir.mkdir()
    
    # Create an output file, but no config file
    (sim_dir / "output00000000.xml").write_text(OUTPUT_XML_T0)

    with pytest.raises(FileNotFoundError):
        sf.sim.summarize_simulation(str(sim_dir))
        
def test_summarize_simulation_column_harmonization(tmp_path):
    """
    Test that columns are correctly harmonized when a cell type disappears.
    
    Time 0: Cells A and B exist.
    Time 1: Only cell A exists.
    """
    # Arrange
    sim_dir = tmp_path / "disappearing_cell_sim"
    sim_dir.mkdir()
    
    config_xml = """
    <PhysiCell_settings><cell_definitions>
        <cell_definition name="A" /><cell_definition name="B" />
    </cell_definitions></PhysiCell_settings>
    """
    
    # Time 0 has A and B
    output_t0 = """
    <MultiCellDS><cellular_information><cell_populations><cell_population>
        <cell ID="0"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0" y="0" z="0"/></state></cell>
        <cell ID="1"><phenotype><cell_type>B</cell_type></phenotype><state><position x="1" y="1" z="0"/></state></cell>
    </cell_population></cell_populations></cellular_information>
    <metadata><current_time>0</current_time></metadata></MultiCellDS>
    """
    
    # Time 1 has only A
    output_t1 = """
    <MultiCellDS><cellular_information><cell_populations><cell_population>
        <cell ID="0"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0" y="0" z="0"/></state></cell>
        <cell ID="2"><phenotype><cell_type>A</cell_type></phenotype><state><position x="0" y="1" z="0"/></state></cell>
    </cell_population></cell_populations></cellular_information>
    <metadata><current_time>60</current_time></metadata></MultiCellDS>
    """

    (sim_dir / "config.xml").write_text(config_xml)
    (sim_dir / "output00000000.xml").write_text(output_t0)
    (sim_dir / "output00000001.xml").write_text(output_t1)
    
    # Act
    summary_df = sf.sim.summarize_simulation(str(sim_dir), write=False)

    # Assert
    assert summary_df.shape[0] == 2
    # Check that a column related to B exists in the final DataFrame
    assert 'B' in summary_df.columns # From cell_type_fractions
    assert 'B_density' in summary_df.columns # From cell_type_density
    
    # Check that the value for B at time 1 is 0.0, not NaN
    assert np.isclose(summary_df.loc[1, 'B'], 0.0)
    assert np.isclose(summary_df.loc[1, 'B_density'], 0.0)
    
    # Check that the value for B at time 0 is not 0.0
    assert not np.isclose(summary_df.loc[0, 'B'], 0.0)