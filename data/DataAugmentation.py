# Fichier : data/DataAugmentation.py
# objectif : Implémentation de diverses techniques de mofication sur nos images
# afin de les rendre plus nombreuses et variées pour l'entraînement du modèle.
# on passe d'environ ~1200 images à plusieurs dizaine milliers sans oublier qu'on
# peut aussi combiner les effets entre eux.

# partie extrêmement importante pour la robustesse du modèle final !

import random
import torch
from torchvision import transforms
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image, ImageFilter


class DataAugmentation:

    @staticmethod
    def adjust_brightness(image, factor=None):
        """
        Réduit ou augmente la luminosité.
        factor < 1 → plus sombre, factor > 1 → plus lumineux
        """
        if factor is None:
            factor = random.uniform(0.2, 3.0)
        return F.adjust_brightness(image, factor)

    @staticmethod
    def adjust_saturation(image, factor=None):
        """
        Diminue ou augmente la saturation.
        """
        if factor is None:
            factor = random.uniform(2.5, 4.5)
        return F.adjust_saturation(image, factor)

    @staticmethod
    def adjust_sharpness(image, factor=None):
        """
        Diminue ou augmente la netteté.
        """
        if factor is None:
            factor = random.uniform(7, 10.0)
        return F.adjust_sharpness(image, factor)

    @staticmethod
    def adjust_hue(image, factor=None):
        """
        Change la teinte (hue). Le facteur doit être entre [-0.5, 0.5].
        """
        if factor is None:
            factor = random.uniform(-0.5, -0.25) if random.random() < 0.5 else random.uniform(0.25, 0.5)
        return F.adjust_hue(image, factor)

    @staticmethod
    def blur(image, kernel_size=None):
        """
        Applique un flou (Gaussian blur).
        """
        if kernel_size is None:
            kernel_size = random.choice([33, 35, 37, 39, 41, 43, 45, 47])  # Doit être impair
        blur_transform = transforms.GaussianBlur(kernel_size=kernel_size)
        return blur_transform(image)

    @staticmethod
    def horizontal_flip(image, p=1.0):
        """
        Retourne l’image horizontalement avec probabilité p.
        """
        if random.random() < p:
            return F.hflip(image)
        return image

    @staticmethod
    def vertical_flip(image, p=1.0):
        """
        Retourne l’image verticalement avec probabilité p.
        """
        if random.random() < p:
            return F.vflip(image)
        return image
    
    @staticmethod
    def gaussian_noise(image, mean=0, std=random.uniform(0.8,1.5)):
        if isinstance(image, Image.Image):
            image = F.to_tensor(image)
            

        noise = torch.randn_like(image) * std + mean
        noisy = image + noise
        noisy = torch.clamp(noisy, 0, 1)
        return F.to_pil_image(noisy)

    @staticmethod
    def motion_blur(image, kernel_size=None, angle=None):
        """
        Applique un flou directionnel (motion blur).
        - kernel_size : taille du kernel (plus grand = plus fort)
        - angle : direction du mouvement en degrés
        """

        if kernel_size is None:
            kernel_size = random.choice([13, 15, 17, 19, 21])  # Doit être impair

        if angle is None:
            angle = random.uniform(0, 360)

        # Kernel initial vide
        kernel = np.zeros((kernel_size, kernel_size))

        # Ligne centrale = direction du flou
        kernel[kernel_size // 2, :] = np.ones(kernel_size)

        # Normalisation
        kernel = kernel / kernel_size

        # Rotation du kernel
        kernel_img = Image.fromarray((kernel * 255).astype(np.uint8))
        kernel_img = kernel_img.rotate(angle)

        kernel = np.array(kernel_img) / 255.0
        kernel = kernel / kernel.sum()

        img_np = np.array(image)

        # Convolution
        from scipy.signal import convolve2d
        r = convolve2d(img_np[:,:,0], kernel, boundary="symm", mode="same")
        g = convolve2d(img_np[:,:,1], kernel, boundary="symm", mode="same")
        b = convolve2d(img_np[:,:,2], kernel, boundary="symm", mode="same")

        out = np.stack([r, g, b], axis=2)
        out = np.clip(out, 0, 255).astype(np.uint8)

        return Image.fromarray(out)

    @staticmethod
    def salt_and_pepper(image, amount=random.uniform(0.25,0.5)):
        if isinstance(image, Image.Image):
            img = np.array(image)
        else:
            img = (image.numpy().transpose(1,2,0) * 255).astype(np.uint8)

        noisy = img.copy()
        num_pixels = img.shape[0] * img.shape[1]

        # sel
        num_salt = int(amount * num_pixels)
        coords = [np.random.randint(0, i - 1, num_salt) for i in img.shape[:2]]
        noisy[coords[0], coords[1], :] = 255

        # poivre
        num_pepper = int(amount * num_pixels)
        coords = [np.random.randint(0, i - 1, num_pepper) for i in img.shape[:2]]
        noisy[coords[0], coords[1], :] = 0

        return Image.fromarray(noisy)

    @staticmethod
    def vignette(image, intensity=None):
        """
        Ajoute une ombre circulaire (vignette).
        - intensity : force de l'ombre (0.3 → 0.8 recommandé)
        """

        if intensity is None:
            intensity = random.uniform(0.3, 0.7)

        img = np.array(image).astype(np.float32) / 255.0
        h, w = img.shape[:2]

        # Coordonnées centrées
        y, x = np.ogrid[:h, :w]
        cy, cx = h / 2, w / 2

        # Distance au centre
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

        # Rayon max = diagonal / 2
        max_dist = np.sqrt(cx**2 + cy**2)

        # Mask de vignette
        mask = 1 - (dist / max_dist) * intensity
        mask = np.clip(mask, 0.3, 1.0)  # éviter noir total

        # Appliquer le masque
        img_vignette = img * mask[..., np.newaxis]

        img_vignette = (img_vignette * 255).astype(np.uint8)
        return Image.fromarray(img_vignette)

    @staticmethod
    def rain(image, intensity=random.uniform(2.4,2.8)): # 0,3 avant
        img = np.array(image).astype(np.uint8)
        rain_layer = np.zeros_like(img, dtype=np.uint8)

        # traits de pluie
        drops = np.random.randint(0, 255, (img.shape[0], img.shape[1]))
        mask = drops < (255 * intensity)

        rain_layer[mask] = [200, 200, 200]
        rain_layer = Image.fromarray(rain_layer).filter(ImageFilter.BLUR)

        blended = Image.blend(image, rain_layer, alpha=0.3)
        return blended

    @staticmethod
    def snow(image, intensity=random.uniform(0.2,0.4)):
        img = np.array(image).astype(np.uint8)
        snow_layer = np.zeros_like(img, dtype=np.uint8)

        # points blancs
        points = np.random.rand(img.shape[0], img.shape[1])
        mask = points < intensity

        snow_layer[mask] = [255, 255, 255]
        snow_layer = Image.fromarray(snow_layer).filter(ImageFilter.GaussianBlur(5))

        blended = Image.blend(image, snow_layer, alpha=0.4)
        return blended

    @staticmethod
    def random_shadow(image, intensity=0.6):
        img = np.array(image).astype(np.uint8)
        h, w = img.shape[:2]

        # Polygone d'ombre random
        top_x = random.randint(0, w)
        top_y = 0
        bot_x = random.randint(0, w)
        bot_y = h

        shadow_mask = np.zeros((h, w), dtype=np.float32)
        for i in range(h):
            if bot_x - top_x != 0:  # éviter division par zéro
                x = int(top_x + (bot_x - top_x) * (i / h))
                shadow_mask[i, :x] = intensity

        img_shadowed = (img * (1 - shadow_mask[:, :, None])).astype(np.uint8)
        return Image.fromarray(img_shadowed)

    @staticmethod
    def perspective(image, distortion=0.5):
        transform = transforms.RandomPerspective(distortion_scale=distortion, p=1.0)
        return transform(image)


    @staticmethod
    def random_augmentation(image):
        ops = [
            DataAugmentation.adjust_brightness,
            DataAugmentation.adjust_saturation,
            DataAugmentation.adjust_sharpness,
            DataAugmentation.adjust_hue,
            DataAugmentation.blur,
            DataAugmentation.gaussian_noise,
            DataAugmentation.motion_blur,
            DataAugmentation.random_shadow,
            DataAugmentation.vignette,
            DataAugmentation.rain,
            DataAugmentation.snow
        ]

        ops_to_apply = random.sample(ops, 3) # 3 effets radndom appliquées à chaque image

        for op in ops_to_apply:
            image = op(image)

        return image