"""
Train Mask R-CNN abnormality segmenter on labeled or synthetic masks.
"""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from configs.segment_config import SegmentConfig, get_segment_config
from models.segmenter import AbnormalitySegmenter, build_segmenter, save_segmenter_checkpoint
from utils.dice_metric import batch_mean_dice, batch_mean_iou

logger = logging.getLogger(__name__)


class SyntheticMaskDataset(Dataset):
    """Generate random images with rectangular abnormal regions for demo training."""

    def __init__(self, num_samples: int = 200, image_size: int = 256, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        size = self.image_size
        image = torch.rand(3, size, size)
        mask = torch.zeros((size, size), dtype=torch.uint8)

        x1 = self.rng.randint(0, size // 2)
        y1 = self.rng.randint(0, size // 2)
        x2 = self.rng.randint(size // 2, size)
        y2 = self.rng.randint(size // 2, size)
        mask[y1:y2, x1:x2] = 1

        boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
        labels = torch.tensor([1], dtype=torch.int64)
        masks = mask.unsqueeze(0).bool()
        target = {"boxes": boxes, "labels": labels, "masks": masks}
        return image, target


class LabeledMaskDataset(Dataset):
    """Load paired PNG images and binary masks from disk."""

    def __init__(self, images_dir: Path, masks_dir: Path) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.files = sorted(self.images_dir.glob("*.png"))
        if not self.files:
            raise FileNotFoundError(f"No images in {images_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        from PIL import Image

        img_path = self.files[index]
        mask_path = self.masks_dir / img_path.name
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask_bin = (mask > 127).astype(np.uint8)

        ys, xs = np.where(mask_bin > 0)
        if len(xs) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, mask_bin.shape[0], mask_bin.shape[1]), dtype=torch.bool)
        else:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
            masks = torch.from_numpy(mask_bin).unsqueeze(0).bool()

        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return tensor, {"boxes": boxes, "labels": labels, "masks": masks}


def collate_fn(batch: list) -> tuple[list[torch.Tensor], list[dict]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def train(config: Optional[SegmentConfig] = None) -> Path:
    config = config or get_segment_config()
    config.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(config.log_dir / "train_segmenter.log")],
        force=True,
    )

    torch.manual_seed(config.seed)
    if config.images_dir.is_dir() and config.masks_dir.is_dir():
        dataset: Dataset = LabeledMaskDataset(config.images_dir, config.masks_dir)
        logger.info("Using labeled masks from %s", config.images_dir)
    else:
        dataset = SyntheticMaskDataset(config.synthetic_samples, image_size=256, seed=config.seed)
        logger.info("Using synthetic dataset (%d samples)", config.synthetic_samples)

    n_val = max(1, int(len(dataset) * config.val_split))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(config.seed)
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = build_segmenter(pretrained=True, device=config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    best_dice = -1.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            images = [img.to(config.device) for img in images]
            targets = [{k: v.to(config.device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        # Validation proxy: synthetic dice on predicted vs GT masks
        model.eval()
        dices, ious = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images_dev = [img.to(config.device) for img in images]
                for img_t, tgt in zip(images_dev, targets):
                    pred_mask = model.predict_masks(img_t)
                    gt_mask = tgt["masks"].float().max(dim=0).values.cpu()
                    dices.append(batch_mean_dice(gt_mask.unsqueeze(0), pred_mask.unsqueeze(0)))
                    ious.append(batch_mean_iou(gt_mask.unsqueeze(0), pred_mask.unsqueeze(0)))

        mean_dice = float(np.mean(dices)) if dices else 0.0
        mean_iou = float(np.mean(ious)) if ious else 0.0
        logger.info("Epoch %d | loss=%.4f | dice=%.4f | iou=%.4f", epoch, train_loss / max(len(train_loader), 1), mean_dice, mean_iou)

        if mean_dice > best_dice:
            best_dice = mean_dice
            save_segmenter_checkpoint(
                config.checkpoint_path,
                model,
                epoch=epoch,
                metrics={"dice": mean_dice, "iou": mean_iou},
                optimizer=optimizer,
            )

    return config.checkpoint_path


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    train()
