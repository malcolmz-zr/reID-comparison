from pathlib import Path
import torch

# general
NUM_EPOCHS = 50
STEP_SIZE = 3e-4
WEIGHT_DECAY = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = Path("runs")
SEED = 0

# dataset
DATA_DIR = Path("data/SeaTurtleIDHeads")
METADATA_DIR = Path("data/metadata.csv")
IMAGE_SIZE = 224
TRAIN_VAL_TEST_RATIO = [0.7, 0.15, 0.15]
assert(sum(TRAIN_VAL_TEST_RATIO) == 1)

# resnet18 backbone model
PRETRAINED = True
EMBEDDING_DIM = 256
DROPOUT = 0.0

# arcface hyperparams
ARCFACE_BATCH_SIZE = 64
ARCFACE_SCALE = 30.0
ARCFACE_MARGIN = 0.50

from dataset import prepare_dataframes
train_len = len(prepare_dataframes(DATA_DIR, METADATA_DIR)[0]) if METADATA_DIR.exists() else 0

# triplet hyperparams
TRIPLET_BATCH_SIZE_P = 16
TRIPLET_BATCH_SIZE_K = 4
TRIPLET_BATCHES_PER_EPOCH = train_len // ARCFACE_BATCH_SIZE
TRIPLET_MARGIN = 0.30

# supcon hyperparams
SUPCON_BATCH_SIZE_P = 16
SUPCON_BATCH_SIZE_K = 4
SUPCON_BATCHES_PER_EPOCH = train_len // ARCFACE_BATCH_SIZE
SUPCON_TEMPERATURE = 0.07
SUPCON_BASE_TEMPERATURE = 0.07
SUPCON_CROP_SCALE = (0.5, 1.0)

# evaluation
TOPK = (1, 5)
EVAL_BATCH_SIZE = 256