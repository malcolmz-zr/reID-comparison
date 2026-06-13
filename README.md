# SeaTurtleIDHeads Re-Identification

This project compares three training objectives: **ArcFace** (https://arxiv.org/pdf/1801.07698), **Supervised Contrastive Learning** (https://arxiv.org/pdf/2004.11362), and **Triplet** loss (https://arxiv.org/pdf/1503.03832), for learning re-identification embeddings on the **SeaTurtleIDHeads** dataset (7,582 head images of 400 individual turtles). All three train a ResNet-18 embedding model and are evaluated identically with cosine-similarity k-NN retrieval, so the loss is the only thing that varies.

## How it works

- **Model** (`models.py`): an ImageNet-pretrained ResNet-18 backbone with its classifier replaced by a `Linear + BatchNorm1d` projection to an `EMBEDDING_DIM`-dimensional embedding.
- **Objectives** (`losses.py`):
  - `arcface` — additive angular-margin softmax over a learned per-identity weight matrix.
  - `supcon` — supervised contrastive loss over two augmented views of each image.
  - `triplet` — batch-hard triplet loss (hardest positive and hardest negative within each batch).
- **Sampling** (`samplers.py`): `triplet` and `supcon` draw P×K batches (P identities × K images, restricted to identities with at least 3 training images); `arcface` uses ordinary (shuffled) mini-batches.
- **Evaluation** (`trainer.py`): embeddings are L2-normalized and ranked by cosine similarity. During training, the train split is the gallery and the validation split is the query set, reporting `top1`, `top5`, and `mAP`.

## Environment setup

The project is developed on Windows. Create a virtual environment and install dependencies:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset setup

Download the images and build the train/val/test metadata:

```bash
python dataset.py
```

This fetches the SeaTurtleIDHeads dataset through the `wildlife-datasets` package, sorts each individual's images by date, and assigns a temporal split (per idetntity) with approximately 70% train / 15% validation / 15% test, with individuals that have fewer than 3 images kept entirely in the training set. Images are written under `data/SeaTurtleIDHeads/` and the resulting labels to `data/metadata.csv`.

## Training

```bash
python training.py --mode arcface
python training.py --mode supcon
python training.py --mode triplet
```

Each run evaluates after every epoch and saves the best checkpoint (selected by `top1`, with `mAP` as a tiebreaker) to `runs/<mode>/best_<epoch>.pt`. After the final epoch, the best checkpoint is reloaded and evaluated once on the test split, so gallery = train + validation, and query = test.

## Tuning hyperparameters

Edit `config.py`. The most important knobs, with their current defaults:

```python
NUM_EPOCHS = 50
STEP_SIZE = 3e-4 # using AdamW learning rate
WEIGHT_DECAY = 1e-4
EMBEDDING_DIM = 256
IMAGE_SIZE = 224
PRETRAINED = True

TRIPLET_BATCH_SIZE_P = 16
TRIPLET_BATCH_SIZE_K = 4
TRIPLET_MARGIN = 0.30

SUPCON_BATCH_SIZE_P = 16
SUPCON_BATCH_SIZE_K = 4
SUPCON_TEMPERATURE = 0.07
SUPCON_CROP_SCALE = (0.5, 1.0) # RandomResizedCrop scale range for the two views

ARCFACE_BATCH_SIZE = 64
ARCFACE_SCALE = 30.0
ARCFACE_MARGIN = 0.50
```

## Results

Final test-set metrics after 50 epochs (gallery = train + validation, query = test):

| Mode    | top1   | top5   | mAP    |
|---------|--------|--------|--------|
| ArcFace | 0.8103 | 0.8503 | 0.7251 |
| Triplet | 0.7069 | 0.8085 | 0.5563 |
| SupCon  | 0.6352 | 0.7704 | 0.4634 |
