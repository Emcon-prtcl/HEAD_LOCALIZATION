# Head Localization with P2PNet

Projet d'apprentissage profond pour la localisation et le comptage de têtes dans les images de foule en utilisant Point-to-Point Network (P2PNet).

## 📋 Description

Ce projet implémente P2PNet, une architecture de réseau de neurones pour le comptage de foules qui prédit directement les positions exactes des têtes plutôt que de générer des cartes de densité.

## 🏗️ Structure du projet

```
Head_localization/
├── datasets/
│   ├── __init__.py
│   ├── shanghaitech_dataset.py  # Dataset ShanghaiTech
│   └── transform.py              # Transformations personnalisées
├── models/
│   ├── __init__.py
│   └── p2pnet.py                 # Architecture P2PNet
├── main.py                        # Script principal
├── utils.py                       # Utilitaires (collate_fn)
└── pyproject.toml                 # Configuration UV
```

## 🚀 Installation

Ce projet utilise [UV](https://github.com/astral-sh/uv) pour la gestion des dépendances.

```bash
# Cloner le repository
git clone https://github.com/votre-username/Head_localization.git
cd Head_localization

# Installer les dépendances
uv sync

# Lancer le script
uv run main.py
```

## 📦 Dépendances

- Python >= 3.8
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- Pillow >= 10.0.0
- scipy >= 1.10.0

## 📊 Dataset

Le projet utilise le dataset **ShanghaiTech** pour l'entraînement et l'évaluation :
- Part A : Scènes très denses
- Part B : Scènes moyennement denses

Structure attendue :
```
.data/
└── ShanghaiTech/
    ├── part_A_final/
    │   ├── train_data/
    │   │   ├── images/
    │   │   └── ground_truth/
    │   └── test_data/
    │       ├── images/
    │       └── ground_truth/
    └── part_B_final/
        └── ...
```

## 🔧 Pipeline de données

1. **Chargement** : Images + annotations de points (fichiers .mat)
2. **Resize** : Redimensionnement du côté court à 224px (préserve l'aspect ratio)
3. **Center Crop** : Crop centré à 224x224
4. **Filtrage** : Suppression des points hors limites
5. **Normalisation** : ImageNet mean/std pour les images

## 🧠 Modèle P2PNet

- **Backbone** : ResNet50 pré-entraîné (ImageNet)
- **Query Embeddings** : 500 points de référence apprenables
- **Output** : Coordonnées (x, y) + confidence pour chaque query

## 📝 TODO

- [ ] Implémenter la loss function (Hungarian matching)
- [ ] Créer la boucle d'entraînement
- [ ] Ajouter les métriques d'évaluation (MAE, RMSE)
- [ ] Sauvegarder les checkpoints
- [ ] Visualiser les prédictions

## 📚 Références

- [P2PNet Paper](https://arxiv.org/abs/2107.12746)
- [ShanghaiTech Dataset](https://github.com/desenzhou/ShanghaiTechDataset)

## 📄 License

MIT
