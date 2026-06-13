from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# refer to: https://arxiv.org/pdf/1503.03832
# for each anchor, uses the farthest positive and closest negative inside the batch
class TripletLoss(nn.Module):

    def __init__(self, margin: float=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(embeddings, dim=1)
        distances = torch.cdist(embeddings, embeddings, p=2)

        labels = labels.view(-1, 1)
        same = labels.eq(labels.t())
        eye = torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
        positive_mask = same & ~eye
        negative_mask = ~same
        hardest_positive = distances.masked_fill(~positive_mask, -1.0).max(dim=1).values
        hardest_negative = distances.masked_fill(~negative_mask, float("inf")).min(dim=1).values
        loss = F.relu(hardest_positive - hardest_negative + self.margin)
        return loss.mean()


# refer to: https://arxiv.org/pdf/2004.11362
# code directly taken (and edited) from https://github.com/HobbitLong/SupContrast/blob/master/losses.py
class SupConLoss(nn.Module):

    def __init__(self, temperature: float=0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size, contrast_count, _ = features.shape
        features = F.normalize(features, dim=2)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_features = contrast_features
        anchor_count = contrast_count

        # compute logits
        anchor_dot_contrast = torch.div(torch.matmul(anchor_features, contrast_features.T), self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point. 
        # Edge case e.g.:- 
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan] 
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss
 
# refer to: https://arxiv.org/pdf/1801.07698v1.pdf
# code directly taken (and edited) from https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/losses.py
class ArcFaceLoss(nn.Module):

    class ArcFaceHead(nn.Module):
        def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.5):
            super().__init__()
            self.scale = scale
            self.margin = margin
            self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
            nn.init.xavier_normal_(self.weight)
            self.cos_m = math.cos(margin)
            self.sin_m = math.sin(margin)
            self.threshold = math.cos(math.pi - margin)  # easy-margin guard
            self.mm = math.sin(math.pi - margin) * margin
    
        def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
            cosine = cosine.clamp(-1+1e-7, 1-1e-7)
            sine = torch.sqrt(1.0 - cosine.pow(2))
            phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
            phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)
    
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            return logits * self.scale
 
    def __init__(self, embedding_dim: int, num_classes: int, scale: float, margin: float):
        super().__init__()
        self.head = self.ArcFaceHead(embedding_dim, num_classes, scale, margin)
        self.ce = nn.CrossEntropyLoss(ignore_index=-1)
 
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self.head(embeddings, labels)
        return self.ce(logits, labels)
