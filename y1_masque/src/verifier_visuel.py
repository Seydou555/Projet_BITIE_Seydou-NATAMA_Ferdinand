import os, glob, random, cv2
import matplotlib.pyplot as plt

DATA = r"C:\Users\SGGCM\Documents\y1_masque\data"
SRC = os.path.join(DATA, "archive (2)")
LABELS = os.path.join(DATA, "labels_yolo")

# Index de toutes les images : nom sans extension -> chemin complet
images = {os.path.splitext(os.path.basename(p))[0]: p
          for p in glob.glob(f"{SRC}/**/*.png", recursive=True)}
print("Images trouvées :", len(images), "| Étiquettes :", len(os.listdir(LABELS)))

COULEURS = {0: (0, 200, 0), 1: (255, 0, 0), 2: (255, 165, 0)}  # vert, rouge, orange (RGB)

plt.figure(figsize=(14, 8))
for i, f in enumerate(random.sample(glob.glob(f"{LABELS}/*.txt"), 4)):
    nom = os.path.splitext(os.path.basename(f))[0]
    img = cv2.cvtColor(cv2.imread(images[nom]), cv2.COLOR_BGR2RGB)
    H, L = img.shape[:2]
    for ligne in open(f).read().splitlines():
        c, xc, yc, w, h = ligne.split()
        xc, yc, w, h = float(xc)*L, float(yc)*H, float(w)*L, float(h)*H
        cv2.rectangle(img, (int(xc-w/2), int(yc-h/2)), (int(xc+w/2), int(yc+h/2)),
                      COULEURS[int(c)], 2)
    plt.subplot(2, 2, i+1); plt.imshow(img); plt.title(nom); plt.axis("off")
plt.show()