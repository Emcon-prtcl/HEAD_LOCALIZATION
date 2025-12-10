import matplotlib.pyplot as plt
from DataAugmentation import DataAugmentation
from PIL import Image

img = Image.open("IMG_1.jpg")

# Affiche 10 versions augmentées
fig, axes = plt.subplots(2, 5, figsize=(20, 8))

for i in range(10):
    aug_img = DataAugmentation.random_augmentation(img)
    ax = axes[i//5, i%5]
    ax.imshow(aug_img)
    ax.axis("off")

plt.show()