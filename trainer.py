from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    def __init__(self, mode, optimizer, device):
        self.mode = mode
        self.optimizer = optimizer
        self.device = device
        self.epoch = 0

    def train_step(self, model: torch.nn.Module, criterion: torch.nn.Module, loader: DataLoader) -> float:
        self.epoch += 1
        model.train()
        criterion.train()

        running_loss = 0.0
        progress = tqdm(loader, desc=f"epoch {self.epoch:>3} {self.mode}", leave=False)

        for step, (images, labels, _, _) in enumerate(progress, start=1):
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            if self.mode == "supcon":
                x = torch.cat([images[0], images[1]], dim=0).to(self.device)
                embeddings = model(x)
                batch_size = labels.size(0)
                features = torch.stack([embeddings[:batch_size], embeddings[batch_size:]], dim=1)
                loss = criterion(features, labels)
            else: # self.mode == "arcface" or self.mode == "triplet"
                images = images.to(self.device)
                embeddings = model(images)
                loss = criterion(embeddings, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += float(loss.item())
            progress.set_postfix(loss=running_loss / step)

        return running_loss / len(loader)


    @torch.no_grad()
    def get_embeddings(self, model: torch.nn.Module, loader: DataLoader):
        model.eval()
        all_embeddings = []
        all_labels = []
        for images, labels, _, _ in tqdm(loader, desc=f"epoch {self.epoch} embedding", leave=False):
            images = images.to(self.device)
            embeddings = model(images)
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels.cpu())
        return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)

    @torch.no_grad()
    def evaluate_step(self, model: torch.nn.Module, gallery_loader: DataLoader, query_loader: DataLoader, topk=(1, 5)) -> Dict[str, float]:
        gallery_embeddings, gallery_labels = self.get_embeddings(model, gallery_loader)
        query_embeddings, query_labels = self.get_embeddings(model, query_loader)
        gallery_embeddings = F.normalize(gallery_embeddings, dim=1)
        query_embeddings = F.normalize(query_embeddings, dim=1)

        similarities = query_embeddings @ gallery_embeddings.T      # [num_queries, num_gallery]
        ranking = similarities.argsort(dim=1, descending=True)      # [num_queries, num_gallery]
        relevant = gallery_labels[ranking] == query_labels[:, None] # [num_queries, num_gallery]
        num_gallery = gallery_embeddings.size(0)
        metrics = {}
        # topk: query is correct if any of its k nearest gallery images share its identity.
        for k in topk:
            metrics[f"top{k}"] = relevant[:, : min(k, num_gallery)].any(dim=1).float().mean().item()
        # mAP: average precision per query, averaged over queries that have at least one match.
        hits = relevant.float()
        precision_at_rank = hits.cumsum(dim=1) / torch.arange(1, num_gallery + 1)
        num_relevant = hits.sum(dim=1)
        average_precision = (precision_at_rank * hits).sum(dim=1) / num_relevant.clamp(min=1)
        metrics["mAP"] = average_precision[num_relevant > 0].mean().item()
 
        return metrics
