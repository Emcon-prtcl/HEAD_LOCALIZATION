import torch
import torch.nn as nn
import torchvision.models as models
from torch.nn import functional as F


class P2PNet(nn.Module):
    """
    Point-to-Point Network (P2PNet) pour le comptage de foules.
    
    Architecture:
    1. Backbone (ResNet/VGG) pré-entraîné pour l'extraction de features
    2. Regression head pour prédire les coordonnées des points
    """
    
    def __init__(self, backbone='resnet50', pretrained=True, num_queries=500):
        """
        Args:
            backbone (str): Type de backbone ('resnet50', 'vgg16', etc.)
            pretrained (bool): Utiliser des poids pré-entraînés ImageNet
            num_queries (int): Nombre maximum de points à prédire
        """
        super(P2PNet, self).__init__()
        
        self.num_queries = num_queries
        
        # 1. Charger le backbone pré-entraîné
        if backbone == 'resnet50':
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            # Retirer les couches FC et pooling
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            feature_dim = 2048  # Dimension de sortie de ResNet50
        elif backbone == 'vgg16':
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = vgg.features
            feature_dim = 512  # Dimension de sortie de VGG16
        else:
            raise ValueError(f"Backbone {backbone} non supporté")
        
        # 2. Réduire la dimension des features
        self.feature_projection = nn.Conv2d(feature_dim, 256, kernel_size=1)
        
        # 3. Regression head pour prédire les coordonnées
        # Prédit num_queries points, chacun avec (x, y, confidence)
        self.regression_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3)  # 3 = (x, y, confidence)
        )
        
        # 4. Query embeddings (points de référence apprenables)
        self.query_embed = nn.Embedding(num_queries, 256)
        
    def forward(self, images):
        """
        Args:
            images: Tensor de forme [batch_size, 3, H, W]
            
        Returns:
            pred_points: Tensor de forme [batch_size, num_queries, 3]
                    où 3 = (x, y, confidence)
        """
        batch_size = images.size(0)
        
        # 1. Extraction de features avec le backbone
        features = self.backbone(images)  # [B, C, H', W']
        
        # 2. Projection des features
        features = self.feature_projection(features)  # [B, 256, H', W']
        B, C, H, W = features.shape
        
        # 3. Aplatir les features spatiales : [B, 256, H, W] -> [B, H*W, 256]
        features_flat = features.permute(0, 2, 3, 1).contiguous()  # [B, H, W, 256]
        features_flat = features_flat.view(B, H * W, 256)  # [B, H*W, 256]
        
        # 4. Obtenir les embeddings de queries
        queries = self.query_embed.weight.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, num_queries, 256]
        
        # 5. Attention simple : pour chaque query, créer une combinaison pondérée des features spatiales
        # scores : [B, num_queries, H*W]
        scores = torch.bmm(queries, features_flat.transpose(1, 2))  # [B, num_queries, H*W]
        scores = scores / (256 ** 0.5)  # Normalisation par sqrt(d)
        attention = F.softmax(scores, dim=2)  # [B, num_queries, H*W]
        
        # 6. Appliquer l'attention aux features spatiales
        # context : [B, num_queries, 256]
        context = torch.bmm(attention, features_flat)  # [B, num_queries, 256]
        
        # 7. Combiner queries et context
        combined = queries + context  # [B, num_queries, 256]
        
        # 8. Prédire les coordonnées pour chaque query
        predictions = self.regression_head(combined)  # [B, num_queries, 3]
        
        # 9. Normaliser : sigmoid pour les coords (0..1) et confidence
        pred_coords = torch.sigmoid(predictions[:, :, :2])  # [B, num_queries, 2]
        pred_confidence = torch.sigmoid(predictions[:, :, 2:3])  # [B, num_queries, 1]
        
        # 10. Concaténer
        pred_points = torch.cat([pred_coords, pred_confidence], dim=-1)  # [B, num_queries, 3]
        
        return pred_points
    
    def predict(self, images, confidence_threshold=0.5):
        """
        Prédiction avec filtrage par seuil de confiance.
        
        Args:
            images: Tensor de forme [batch_size, 3, H, W]
            confidence_threshold: Seuil pour filtrer les prédictions
            
        Returns:
            Liste de tensors, un par image, contenant les points filtrés [N, 2]
        """
        self.eval()
        with torch.no_grad():
            pred_points = self.forward(images)  # [B, num_queries, 3]
            
            filtered_predictions = []
            for i in range(pred_points.size(0)):
                # Filtrer par confiance
                mask = pred_points[i, :, 2] > confidence_threshold
                filtered_points = pred_points[i, mask, :2]  # [N, 2]
                filtered_predictions.append(filtered_points)
            
            return filtered_predictions


# Version simplifiée pour débuter
class P2PNetSimple(nn.Module):
    """Version simplifiée de P2PNet pour le débogage."""
    
    def __init__(self, backbone='resnet50', pretrained=True, num_queries=300):
        super(P2PNetSimple, self).__init__()
        
        self.num_queries = num_queries
        
        # Backbone
        if backbone == 'resnet50':
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            feature_dim = 2048
        else:
            raise ValueError(f"Backbone {backbone} non supporté")
        
        # Head simplifié
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, num_queries * 3),  # num_queries * (x, y, conf)
        )
        
    def forward(self, images):
        features = self.backbone(images)
        predictions = self.head(features)
        predictions = predictions.view(-1, self.num_queries, 3)
        
        # Normaliser
        pred_coords = torch.sigmoid(predictions[:, :, :2])
        pred_confidence = predictions[:, :, 2:3]
        
        return torch.cat([pred_coords, pred_confidence], dim=-1)