import xml.etree.ElementTree as ET

urdf_path = "urdf/flexiv_bimanual.urdf"

tree = ET.parse(urdf_path)
root = tree.getroot()

links = {l.attrib["name"] for l in root.findall("link")}
bad = []

for j in root.findall("joint"):
    jname = j.attrib.get("name", "<noname>")
    parent = j.find("parent")
    child = j.find("child")

    parent_link = parent.attrib.get("link", "") if parent is not None else ""
    child_link = child.attrib.get("link", "") if child is not None else ""

    if child_link not in links:
        bad.append(("child_missing", jname, child_link))
    if parent_link and parent_link not in links:
        bad.append(("parent_missing", jname, parent_link))

print("Total links:", len(links))
print("Bad joints:", len(bad))
for item in bad[:50]:
    print(item)

# Also check how many root candidates exist
child_links = {j.find("child").attrib["link"] for j in root.findall("joint") if j.find("child") is not None}
roots = sorted(list(links - child_links))
print("Root candidates:", roots[:50], " ... count=", len(roots))
