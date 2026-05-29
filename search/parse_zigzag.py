import xml.etree.ElementTree as ET

file_name = r'C:\Users\lotte\Documents\zigzag\example_result_file\example_result_file_complete_version.xml'

root = ET.parse(file_name).getroot()
print(root.tag)
enclosures = root.findall(".//latency_cycle_with_data_loading")
for enclosure in  enclosures:
    print(enclosure.attrib)
