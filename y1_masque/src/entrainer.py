import os, time
import shutil
from ultralytics import YOLO

DATA_YAML = r"C:\Users\SGGCM\Documents\y1_masque\data\masque.yaml"
RUNS = r"C:\Users\SGGCM\Documents\y1_masque\runs"

shutil.copy('yolo11n.pt', '/content/drive/MyDrive/yolo11n.pt')   # yolo11s.pt aussi si besoin
shutil.copy('yolo11s.pt', '/content/drive/MyDrive/yolo11s.pt')

model = YOLO("yolo11n.pt")   # poids COCO pré-entraînés (transfer learning)
debut = time.time()
model.train(
    data=DATA_YAML, epochs=50, imgsz=416, batch=8, device="cpu",
    workers=2, patience=15, seed=0, plots=True,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, fliplr=0.5, mosaic=1.0, scale=0.5,
    project=RUNS, name="masque_yolo11n", exist_ok=True)
print(f"Durée : {(time.time()-debut)/60:.1f} min")