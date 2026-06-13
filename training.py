from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import random

import config
from dataset import SeaTurtleReIDDataset, build_transform, prepare_dataframes
from losses import ArcFaceLoss, TripletLoss, SupConLoss
from models import ResNet18Embedder
from samplers import PKBatchSampler
from trainer import Trainer


parser = argparse.ArgumentParser(description="SeaTurtleIDHeads re-identification training")
parser.add_argument("--mode", required=True, choices=["triplet", "supcon", "arcface"])
args = parser.parse_args()

random.seed(config.SEED)
np.random.seed(config.SEED)
torch.manual_seed(config.SEED)

run_dir = config.OUTPUT_DIR / args.mode
run_dir.mkdir(parents=True, exist_ok=True)

train_df, val_df, test_df, num_classes = prepare_dataframes(config.DATA_DIR, config.METADATA_DIR)

print(f"loaded {len(train_df)} train images and {len(val_df)} validation/query images.")
print(f"number of identities: {num_classes}")
train_transform = build_transform(
    config.IMAGE_SIZE, train=True, 
    two_crops=args.mode == "supcon", 
    crop_scale=config.SUPCON_CROP_SCALE if args.mode == "supcon" else None
)
eval_transform = build_transform(config.IMAGE_SIZE, train=False)
train_dataset = SeaTurtleReIDDataset(train_df, transform=train_transform)
gallery_dataset = SeaTurtleReIDDataset(train_df, transform=eval_transform)
query_dataset = SeaTurtleReIDDataset(val_df, transform=eval_transform)

if args.mode == "triplet":
    batch_sampler = PKBatchSampler(labels=train_df["label"],  
                                   p=config.TRIPLET_BATCH_SIZE_P, k=config.TRIPLET_BATCH_SIZE_K, 
                                   batches_per_epoch=config.TRIPLET_BATCHES_PER_EPOCH, seed=config.SEED)
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler)
    criterion = TripletLoss(margin=config.TRIPLET_MARGIN)
elif args.mode == "supcon":
    batch_sampler = PKBatchSampler(labels=train_df["label"], 
                                   p=config.SUPCON_BATCH_SIZE_P, k=config.SUPCON_BATCH_SIZE_K, 
                                   batches_per_epoch=config.SUPCON_BATCHES_PER_EPOCH, seed=config.SEED)
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler)
    criterion = SupConLoss(config.SUPCON_TEMPERATURE, config.SUPCON_BASE_TEMPERATURE)
else: # args.mode == "arcface":
    train_loader = DataLoader(train_dataset, batch_size=config.ARCFACE_BATCH_SIZE, shuffle=True, drop_last=True)
    criterion = ArcFaceLoss(config.EMBEDDING_DIM, num_classes, config.ARCFACE_SCALE, config.ARCFACE_MARGIN).to(config.DEVICE)
    
gallery_loader = DataLoader(gallery_dataset, batch_size=config.EVAL_BATCH_SIZE, shuffle=False)
query_loader = DataLoader(query_dataset, batch_size=config.EVAL_BATCH_SIZE, shuffle=False)

model = ResNet18Embedder(embedding_dim=config.EMBEDDING_DIM, pretrained=config.PRETRAINED, dropout=config.DROPOUT).to(config.DEVICE)
optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()), lr=config.STEP_SIZE, weight_decay=config.WEIGHT_DECAY)
trainer = Trainer(mode=args.mode, optimizer=optimizer, device=config.DEVICE)

best_top1 = -1.0
best_map = -1.0
best_model_path = ""
for _ in range(config.NUM_EPOCHS):
    train_loss = trainer.train_step(model, criterion, train_loader)

    metrics = trainer.evaluate_step(model, gallery_loader, query_loader, topk=config.TOPK)
    metric_text = " ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
    print(f"epoch {trainer.epoch:>3} {args.mode}: train_loss={train_loss:.4f} {metric_text}")

    if (metrics["top1"], metrics["mAP"]) > (best_top1, best_map):
        best_top1 = metrics["top1"]
        best_map = metrics["mAP"]
        best_model_path = run_dir / f"best_{trainer.epoch}.pt"
        torch.save(model.state_dict(), best_model_path)
        print("best model updated")


model.load_state_dict(torch.load(best_model_path, map_location=config.DEVICE))
print(f"loaded {best_model_path} for final test evaluation")
final_gallery_df = pd.concat([train_df, val_df], ignore_index=True)
final_gallery_loader = DataLoader(SeaTurtleReIDDataset(final_gallery_df, transform=eval_transform), batch_size=config.EVAL_BATCH_SIZE, shuffle=False)
test_loader = DataLoader(SeaTurtleReIDDataset(test_df, transform=eval_transform), batch_size=config.EVAL_BATCH_SIZE, shuffle=False)
test_metrics = trainer.evaluate_step(model, final_gallery_loader, test_loader, topk=config.TOPK)
metric_text = " ".join([f"{k}={v:.4f}" for k, v in test_metrics.items()])
print(f"test metrics: {metric_text} ({len(test_df)} queries vs {len(final_gallery_df)} gallery images)")
