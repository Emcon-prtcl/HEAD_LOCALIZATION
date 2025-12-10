# Fichier : data/testdata.py
# Objectif : Générer la palette d'effets aléatoires qu'on applique 
# à nos images. Il y a 16 effets en tout.

from DataAugmentation import DataAugmentation as DA
from PIL import Image
import matplotlib.pyplot as plt
import math

# Charger une image
img = Image.open("Lina.jpg")

def generate_palette(image, index):
    """Génère et affiche une palette complète d’augmentations."""
    augmented_images = {
        "original": image,
        "brightness": DA.adjust_brightness(image),
        "saturation": DA.adjust_saturation(image),
        "sharpness": DA.adjust_sharpness(image),
        "hue": DA.adjust_hue(image),
        "blur": DA.blur(image),
        "flip_h": DA.horizontal_flip(image),
        "flip_v": DA.vertical_flip(image),
        "gaussian": DA.gaussian_noise(image),
        "motion": DA.motion_blur(image),
        "salt_pepper": DA.salt_and_pepper(image),
        "vignette": DA.vignette(image),
        "rain": DA.rain(image),
        "snow": DA.snow(image),
        "shadow": DA.random_shadow(image),
        "perspective": DA.perspective(image),
    }

    num_imgs = len(augmented_images)
    cols = 4                                 # tu peux changer
    rows = math.ceil(num_imgs / cols)        # auto-calcul

    plt.figure(figsize=(16, rows * 4))
    plt.suptitle(f"Palette {index}", fontsize=20)

    for i, (name, img_aug) in enumerate(augmented_images.items()):
        plt.subplot(rows, cols, i + 1)
        plt.title(name, fontsize=10)
        plt.imshow(img_aug)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


# Générer 2 palettes
for p in range(1, 3):
    generate_palette(img, p)
