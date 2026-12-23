"""The LSTM of model v3: training for a fixed number of epochs on all windows of a dataset, as in live operation, which
has no validation split (the epochs are the median best epoch of its validation runs in phase 3, "final_epochs" in
configs/lstm_v3.toml), and its forecasts.

The loss is the squared error of the scaled prices, or the Huber loss, which grows only linearly for errors above
huber_delta and lets the spikes weigh less; AdamW with a learning rate that halves when the training loss has not
fallen for 3 epochs. The seed fixes the initial weights and the order of the batches.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from spotforecast.data.dataset import EnergyDataset, get_feature_dims, split_history_future_batch_transform
from spotforecast.models.lstm import EnergyLSTMNet, build_model


def seed_torch(seed: int):
    """Seeds the global generators of numpy, torch and python and makes cuDNN deterministic."""
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed % (2**64 - 1))
    random.seed(seed % (2**64 - 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_criterion(config: dict) -> nn.Module:
    """The training loss of the config: "mse", or "huber" with huber_delta in the scaled space."""
    if config["loss"] == "huber":
        return nn.HuberLoss(delta=config["huber_delta"])
    return nn.MSELoss(reduction="mean")


def train(config: dict, train_ds: Dataset, device: torch.device) -> EnergyLSTMNet:
    """Builds the LSTM of the config and trains it for config["epochs"] epochs on train_ds; the model of the last epoch
    is returned."""
    seed_torch(config["seed"])
    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                        pin_memory=torch.cuda.is_available(), generator=generator)
    model = build_model(config, *get_feature_dims(train_ds), rng=generator).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = build_criterion(config)

    for epoch in range(config["epochs"]):
        model.train()
        total, count = 0.0, 0
        for x, y in loader:
            x, y = split_history_future_batch_transform(x, y, device, train=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            count += len(y)
        print(f"Epoch {epoch + 1}/{config['epochs']} | Train loss: {total / count:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        scheduler.step(total / count)
    return model


@torch.no_grad()
def predict(model: nn.Module, ds: EnergyDataset, device: torch.device, batch_size: int=256
            ) -> tuple[np.ndarray, np.ndarray]:
    """Scaled price forecasts and targets for all windows of a dataset, both of shape (days, horizon)."""
    model.eval()
    preds, ys = [], []
    for x, y in DataLoader(ds, batch_size=batch_size):
        x, y = split_history_future_batch_transform(x, y, device, train=False)
        preds.append(model(x).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(ys)


def load_exported(path: Path, device: torch.device) -> tuple[EnergyLSTMNet, dict]:
    """An LSTM saved by spotforecast.v3.final.export (models/v3/*.pth with its *.json) and its config."""
    with open(path.with_suffix(".json")) as f:
        info = json.load(f)
    model = build_model(info["config"], *info["feature_dims"]).to(device)
    model.load_state_dict(torch.load(path.with_suffix(".pth"), map_location=device, weights_only=True))
    model.eval()
    return model, info["config"]
