import torch


def collate_fn(batch):
    """
    Fonction de collate personnalisée pour gérer des nombres variables de points par image.
    
    Args:
        batch: Liste de tuples (image, points) du dataset
        
    Returns:
        images: Tensor de forme [batch_size, 3, H, W]
        targets: Liste de tensors, chacun de forme [N_i, 2] où N_i varie par image
    """
    images, targets = zip(*batch)
    
    # Stack images into a single tensor
    images = torch.stack(images, dim=0)
    
    # Keep targets as a list (each can have different lengths)
    return images, list(targets)