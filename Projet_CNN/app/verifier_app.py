# Vérifie la chaîne de l'application (prétraitement + ONNX) sur les 10 000 images de test.
# Usage (depuis le dossier app/) : python verifier_app.py ../fashion-mnist_test.csv
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from app import classer, mettre_au_format_fashion_mnist, probabilites

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../fashion-mnist_test.csv")
X = df.iloc[:, 1:].to_numpy(np.uint8).reshape(-1, 28, 28)
y = df["label"].to_numpy()
rng = np.random.default_rng(0)


def agrandie(a):
    """Image agrandie x10 (comme les exemples de l'application)."""
    return Image.fromarray(a).resize((280, 280), Image.NEAREST)


def fausse_photo(a):
    """Simule une photo : fond clair grisé, couleur, vêtement plus petit et décentré dans le cadre."""
    taille = int(rng.integers(150, 260))
    vet = Image.fromarray(255 - a).resize((taille, taille), Image.BILINEAR)   # vêtement sombre sur fond blanc
    fond = int(rng.integers(200, 245))
    cadre = Image.new("L", (400, 360), fond)
    masque = Image.fromarray((a > 0).astype(np.uint8) * 255).resize((taille, taille), Image.BILINEAR)
    cadre.paste(vet, (int(rng.integers(0, 400 - taille)), int(rng.integers(0, 360 - taille))), masque)
    return cadre.convert("RGB")


for nom, transfo in [("28 x 28 d'origine", Image.fromarray), ("agrandies x10", agrandie),
                     ("fausses photos (fond clair, décentré, RGB)", fausse_photo)]:
    preds = np.array([probabilites(mettre_au_format_fashion_mnist(transfo(a))).argmax() for a in X])
    print(f"{nom:45s}: précision {np.mean(preds == y):.2%}")

photo = Image.new("RGB", (1200, 1600), (235, 235, 235))     # photo de téléphone typique
classer(photo)
t = time.perf_counter()
for _ in range(50):
    classer(photo)
print(f"Temps de réponse moyen pour une photo 1200 x 1600 : {(time.perf_counter() - t) / 50 * 1000:.1f} ms")
