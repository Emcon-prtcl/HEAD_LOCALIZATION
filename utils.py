import torch

def collate_fn(batch):
    images, targets = zip(*batch)
    
    # Stack images into a single tensor
    images = torch.stack(images, dim=0)
    
    # Keep targets as a list
    return images, list(targets)