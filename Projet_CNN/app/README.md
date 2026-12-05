---
title: Reconnaissance de vêtements (Fashion-MNIST)
emoji: 👕
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Reconnaissance de vêtements - Fashion-MNIST (Projet C1)

L'utilisateur dépose la photo d'un vêtement. L'application la convertit en image 28 x 28 en niveaux de gris,
au format Fashion-MNIST, et un CNN exporté en ONNX renvoie les **3 classes les plus probables**.

- **Modèle :** CNN à 2 blocs `(Conv -> BatchNorm -> ReLU) x 2 -> MaxPool -> Dropout`, entraîné avec une augmentation
  légère (miroir horizontal, décalage de ± 2 pixels). Il compte 871 338 paramètres.
- **Précision sur le jeu de test (10 000 images) : 94,95 %**, et 99,8 % en top-3.
- **Inférence :** ONNX Runtime sur CPU, sans PyTorch. Environ 15 ms par photo.

**Prétraitement** (identique à l'entraînement) :
1. niveaux de gris ;
2. inversion si le fond est clair, pour obtenir un vêtement clair sur fond noir ;
3. recadrage sur le vêtement ;
4. plus grand côté ramené à 28 pixels et centrage ;
5. normalisation avec la moyenne (0,2863) et l'écart-type (0,3529) du jeu d'entraînement.

**Fichiers :**
- `app.py` : application Gradio ;
- `modele.onnx` : le modèle ;
- `meta.json` : classes et paramètres de normalisation ;
- `requirements.txt` ;
- `exemples/` : une image de test par classe ;
- `verifier_app.py` : vérification de la chaîne sur le jeu de test (non nécessaire au Space).

**Lancement local :**
```
pip install gradio onnxruntime numpy pillow
python app.py
```
Puis ouvrir http://127.0.0.1:7860.
