from torchvision.datasets.vision import VisionDataset
from pathlib import Path
from PIL import Image
import scipy.io as sio


class ShanghaiTechDataset(VisionDataset):

    def __init__(self, root_dir, part="A", split="train", transform=None, target_transform=None, transforms=None):
        """
        Args:
            root_dir (str): 
                Path to the directory containing the "ShanghaiTech" folder.
            part (str): 
                Either "A" or "B", selecting ShanghaiTech Part A or Part B.
            split (str):
                Either "train" or "test", selecting the corresponding split.
            transform (callable, optional): 
                A function applied only to the input image (a PIL RGB image).
            target_transform (callable, optional):
                A function applied only to the target (a list of (x, y) head-point coordinates).
            transforms (callable, optional): 
                A function applied to both image and target that returns transformed versions of both.
        """
        super().__init__(root=root_dir, transform=transform, target_transform=target_transform, transforms=transforms)
        self.part = part
        self.split = split
        self.root = Path(root_dir) / "ShanghaiTech_Crowd_Counting_Dataset"
        self.img_dir = self.root / f"part_{part}_final" / f"{split}_data" / "images"
        self.gt_dir  = self.root / f"part_{part}_final" / f"{split}_data" / "ground_truth"
        self.image_files = sorted([p for p in self.img_dir.iterdir() if p.suffix == ".jpg"])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        gt_path  = self.gt_dir / f"GT_{img_path.stem}.mat"

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Load ground truth (MATLAB file)
        mat = sio.loadmat(gt_path)
        points = mat["image_info"][0,0][0,0][0]  # Nx2 array of head annotations
        points = points.tolist()

        # Apply transforms (inherited from VisionDataset)
        if self.transforms is not None:
            image, points = self.transforms(image, points)

        return image, points