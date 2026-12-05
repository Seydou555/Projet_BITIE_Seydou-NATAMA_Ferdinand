# Conversion Pascal VOC (XML) -> YOLO (TXT), d'après TP06
import glob, os
import xml.etree.ElementTree as ET

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]
#DATA = os.path.abspath("../data")
DATA = r"C:\Users\SGGCM\Documents\y1_masque\data"

def voc_vers_yolo(chemin_xml):
    """Renvoie les lignes YOLO d'un fichier XML Pascal VOC."""
    racine = ET.parse(chemin_xml).getroot()
    L = int(racine.find("size/width").text)
    H = int(racine.find("size/height").text)
    lignes = []
    for obj in racine.findall("object"):
        nom = obj.find("name").text
        b = obj.find("bndbox")
        x1 = float(b.find("xmin").text); y1 = float(b.find("ymin").text)
        x2 = float(b.find("xmax").text); y2 = float(b.find("ymax").text)
        # Léger rognage : les coordonnées doivent rester dans [0, 1]
        xc = min(max((x1 + x2) / 2 / L, 0), 1)
        yc = min(max((y1 + y2) / 2 / H, 0), 1)
        w  = min(max((x2 - x1) / L, 0), 1)
        h  = min(max((y2 - y1) / H, 0), 1)
        lignes.append(f"{CLASSES.index(nom)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lignes

os.makedirs(f"{DATA}/labels_yolo", exist_ok=True)
n_obj = 0
for chemin_xml in glob.glob(f"{DATA}/annotations/*.xml"):
    lignes = voc_vers_yolo(chemin_xml)
    nom_txt = os.path.basename(chemin_xml).replace(".xml", ".txt")
    with open(f"{DATA}/labels_yolo/{nom_txt}", "w") as f:
        f.write("\n".join(lignes))
    n_obj += len(lignes)
print(f"{n_obj} objets convertis dans {DATA}/labels_yolo")