import torch
import torchvision.transforms.functional as TF
from PIL import Image
import random


class Compose:
    """Applique une séquence de transforms à l'image et aux points."""
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, points):
        for t in self.transforms:
            image, points = t(image, points)
        return image, points


class Resize:
    """Redimensionne l'image et ajuste les coordonnées des points."""
    def __init__(self, size):
        """
        Args:
            size (tuple or int): (height, width) ou taille unique pour carré
        """
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, image, points):
        old_w, old_h = image.size  # PIL format: (width, height)
        new_h, new_w = self.size
        
        # Redimensionner l'image
        image = TF.resize(image, self.size)
        
        # Ajuster les coordonnées des points
        scale_x = new_w / old_w
        scale_y = new_h / old_h
        
        points = [[x * scale_x, y * scale_y] for x, y in points]
        
        return image, points


class RandomHorizontalFlip:
    """Retourne l'image horizontalement avec une probabilité p."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, points):
        if random.random() < self.p:
            w, h = image.size
            image = TF.hflip(image)
            # Inverser les coordonnées x
            points = [[w - x, y] for x, y in points]
        return image, points


class ToTensor:
    """Convertit l'image PIL en tensor et normalise."""
    def __init__(self, normalize=True):
        self.normalize = normalize

    def __call__(self, image, points):
        # Convertir l'image en tensor [C, H, W] et normaliser [0, 1]
        image = TF.to_tensor(image)
        
        if self.normalize:
            # Normalisation ImageNet
            image = TF.normalize(image, 
                                mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        
        # Convertir points en tensor
        points = torch.tensor(points, dtype=torch.float32)
        
        return image, points


class RandomCrop:
    """Crop aléatoire de l'image avec ajustement des points."""
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, image, points):
        w, h = image.size
        new_h, new_w = self.size
        
        if w < new_w or h < new_h:
            # Si l'image est trop petite, la redimensionner d'abord
            image = TF.resize(image, (max(new_h, h), max(new_w, w)))
            w, h = image.size
        
        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)
        
        image = TF.crop(image, top, left, new_h, new_w)
        
        # Ajuster les points et filtrer ceux hors du crop
        new_points = []
        for x, y in points:
            new_x = x - left
            new_y = y - top
            # Garder seulement les points dans le crop
            if 0 <= new_x < new_w and 0 <= new_y < new_h:
                new_points.append([new_x, new_y])
        
        return image, new_points
    


class ResizeShortestSide:
    """Redimensionne en gardant l'aspect ratio (côté le plus court = target)."""
    def __init__(self, target_size):
        """
        Args:
            target_size (int): Taille cible pour le côté le plus court
        """
        self.target_size = target_size

    def __call__(self, image, points):
        old_w, old_h = image.size  # PIL format: (width, height)
        
        # Déterminer le côté le plus court
        if old_h < old_w:
            # Hauteur est plus courte
            new_h = self.target_size
            new_w = int(old_w * (self.target_size / old_h))
        else:
            # Largeur est plus courte (ou égale)
            new_w = self.target_size
            new_h = int(old_h * (self.target_size / old_w))
        
        # Redimensionner l'image
        image = TF.resize(image, (new_h, new_w))
        
        # Calculer les facteurs d'échelle
        scale_x = new_w / old_w
        scale_y = new_h / old_h
        
        # Ajuster les coordonnées des points
        points = [[x * scale_x, y * scale_y] for x, y in points]
        
        return image, points


class CenterCrop:
    """Crop au centre de l'image avec ajustement des points."""
    def __init__(self, size):
        """
        Args:
            size (tuple or int): (height, width) ou taille unique pour carré
        """
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, image, points):
        w, h = image.size
        crop_h, crop_w = self.size
        
        # Calculer les offsets pour centrer le crop
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        
        # Si l'image est plus petite que le crop désiré, ajuster
        if w < crop_w or h < crop_h:
            # Pad l'image pour qu'elle soit assez grande
            pad_w = max(0, crop_w - w)
            pad_h = max(0, crop_h - h)
            image = TF.pad(image, [pad_w // 2, pad_h // 2, 
                                   pad_w - pad_w // 2, pad_h - pad_h // 2])
            # Ajuster les points pour le padding
            points = [[x + pad_w // 2, y + pad_h // 2] for x, y in points]
            w, h = image.size
            left = (w - crop_w) // 2
            top = (h - crop_h) // 2
        
        # Faire le crop
        image = TF.crop(image, top, left, crop_h, crop_w)
        
        # Ajuster et filtrer les points
        new_points = []
        for x, y in points:
            new_x = x - left
            new_y = y - top
            # Garder seulement les points dans le crop
            if 0 <= new_x < crop_w and 0 <= new_y < crop_h:
                new_points.append([new_x, new_y])
        
        return image, new_points


class FilterOutOfBoundsPoints:
    """Filtre les points qui sont hors des limites de l'image."""
    def __call__(self, image, points):
        if isinstance(image, torch.Tensor):
            # Si l'image est un tensor [C, H, W]
            _, h, w = image.shape
        else:
            # Si l'image est PIL
            w, h = image.size
        
        # Filtrer les points valides
        filtered_points = []
        for x, y in points:
            if 0 <= x < w and 0 <= y < h:
                filtered_points.append([x, y])
        
        return image, filtered_points


class NormalizeImageOnly:
    """Normalise uniquement l'image (pas les points)."""
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, image, points):
        # Convertir l'image en tensor si ce n'est pas déjà fait
        if not isinstance(image, torch.Tensor):
            image = TF.to_tensor(image)
        
        # Normaliser l'image
        image = TF.normalize(image, mean=self.mean, std=self.std)
        
        # Convertir les points en tensor (sans normalisation)
        if not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        
        return image, points

