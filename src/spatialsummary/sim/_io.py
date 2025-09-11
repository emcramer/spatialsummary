import xml.etree.ElementTree as ET

def extract_cell_types_from_xml(xml_file: str) -> list[str]:
    """
    Extracts the distinct cell types from a PhysiCell settings XML file.
    
    (Your original docstring and code for extract_cell_types)
    """
    # ... your code for extract_cell_types ...
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        cell_types = set()
        for cell_def in root.findall('.//cell_definition'):
            cell_type = cell_def.get('name')
            if cell_type:
                cell_types.add(cell_type)
        return sorted(list(cell_types))
    except FileNotFoundError as e:
        # Handle exceptions...
        print(f"File Not Found!\n{e}")
        return []