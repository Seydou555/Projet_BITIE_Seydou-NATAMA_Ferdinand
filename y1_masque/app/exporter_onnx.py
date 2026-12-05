from ultralytics import YOLO

# Charge votre modèle entraîné
modele = YOLO(r"C:\Users\SGGCM\Documents\y1_masque\app\best.pt")

# Exporte en ONNX (imgsz=640 par défaut ; mettez 416 si vous l'avez entraîné en 416)
chemin = modele.export(format="onnx", imgsz=640)
print("Export réussi :", chemin)