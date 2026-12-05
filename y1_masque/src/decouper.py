# Découpage 70/20/10 avec graine fixée
import glob, os, random, shutil, collections

DATA = r"C:\Users\SGGCM\Documents\y1_masque\data"
CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]
random.seed(0)   # graine fixée : découpage reproductible

images = sorted(glob.glob(f"{DATA}/images/*.png"))
random.shuffle(images)
n = len(images)
decoupe = {
    "train": images[: int(0.70 * n)],
    "val":   images[int(0.70 * n) : int(0.90 * n)],
    "test":  images[int(0.90 * n) :],
}

for split, liste in decoupe.items():
    os.makedirs(f"{DATA}/dataset/images/{split}", exist_ok=True)
    os.makedirs(f"{DATA}/dataset/labels/{split}", exist_ok=True)
    for img in liste:
        shutil.copy(img, f"{DATA}/dataset/images/{split}/")
        txt = os.path.basename(img).rsplit(".", 1)[0] + ".txt"
        shutil.copy(f"{DATA}/labels_yolo/{txt}", f"{DATA}/dataset/labels/{split}/")
    print(f"{split}: {len(liste)} images")

comptes = collections.Counter()
for split in decoupe:
    for txt in glob.glob(f"{DATA}/dataset/labels/{split}/*.txt"):
        for ligne in open(txt):
            comptes[ligne.split()[0]] += 1
print("Objets par classe :", {CLASSES[int(k)]: v for k, v in sorted(comptes.items())})