"""Adam pretraining plus LBFGS fine-tuning without test-set feedback."""
from pathlib import Path
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class TrainingHistory:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, epoch: int, train_loss: float, lr: float, stage: str, lbfgs_iter: int = -1) -> None:
        self.records.append({"stage": stage, "epoch": epoch, "lbfgs_iter": lbfgs_iter,
                             "train_loss": train_loss, "learning_rate": lr})

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(filepath, index=False)


def _tensor(data: np.ndarray, model: nn.Module, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=model._torch_dtype, device=device)


def _full_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        value = nn.functional.mse_loss(model(X), y).item()
    return value


def train_adam(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
               device: torch.device, config) -> tuple[nn.Module, TrainingHistory, float, float]:
    X_t, y_t = _tensor(X_train, model, device), _tensor(y_train, model, device)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=config.BATCH_SIZE, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=config.ADAM_LEARNING_RATE,
                           weight_decay=config.ADAM_WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE, min_lr=config.LR_SCHEDULER_MIN_LR)
    criterion = nn.MSELoss()
    best_loss, best_state, patience = float("inf"), copy.deepcopy(model.state_dict()), 0
    history, started = TrainingHistory(), time.time()

    for epoch in range(1, config.ADAM_EPOCHS + 1):
        model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
        train_loss = _full_loss(model, X_t, y_t)
        lr = optimizer.param_groups[0]["lr"]
        history.add(epoch, train_loss, lr, "adam")
        scheduler.step(train_loss)
        if train_loss < best_loss - config.MIN_DELTA:
            best_loss, best_state, patience = train_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
        if patience >= config.EARLY_STOPPING_PATIENCE:
            print(f"    Adam early stopping at epoch {epoch}; best training MSE={best_loss:.8g}")
            break
    model.load_state_dict(best_state)
    return model, history, time.time() - started, best_loss


def train_lbfgs(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                device: torch.device, config) -> tuple[nn.Module, TrainingHistory, float, float]:
    X_t, y_t = _tensor(X_train, model, device), _tensor(y_train, model, device)
    optimizer = optim.LBFGS(model.parameters(), lr=config.LBFGS_LEARNING_RATE,
                            max_iter=config.LBFGS_MAX_ITER, history_size=config.LBFGS_HISTORY_SIZE,
                            tolerance_grad=config.LBFGS_TOLERANCE_GRAD,
                            tolerance_change=config.LBFGS_TOLERANCE_CHANGE,
                            line_search_fn=config.LBFGS_LINE_SEARCH_FN)
    criterion, history = nn.MSELoss(), TrainingHistory()
    best_loss, best_state, count = _full_loss(model, X_t, y_t), copy.deepcopy(model.state_dict()), [0]

    def closure() -> torch.Tensor:
        nonlocal best_loss, best_state
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        count[0] += 1
        value = float(loss.item())
        history.add(0, value, optimizer.param_groups[0]["lr"], "lbfgs", count[0])
        if value < best_loss:
            best_loss, best_state = value, copy.deepcopy(model.state_dict())
        return loss

    started = time.time()
    model.train()
    optimizer.step(closure)
    # Capture the post-step state too; closure states precede the optimizer update.
    final_loss = _full_loss(model, X_t, y_t)
    if final_loss < best_loss:
        best_loss, best_state = final_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history, time.time() - started, best_loss


def train_full_pipeline(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                        device: torch.device, config) -> dict:
    adam_model, adam_history, adam_time, adam_loss = train_adam(
        model, X_train, y_train, device, config)
    adam_state = copy.deepcopy(adam_model.state_dict())
    lbfgs_model, lbfgs_history, lbfgs_time, lbfgs_loss = train_lbfgs(
        adam_model, X_train, y_train, device, config)
    lbfgs_state = copy.deepcopy(lbfgs_model.state_dict())
    if lbfgs_loss < adam_loss:
        final_stage, final_model = "adam+lbfgs", lbfgs_model
    else:
        final_stage, final_model = "adam", adam_model
        final_model.load_state_dict(adam_state)
    adam_history.records.extend(lbfgs_history.records)
    return {"final_model": final_model, "adam_best_state": adam_state,
            "lbfgs_best_state": lbfgs_state, "adam_train_loss": adam_loss,
            "lbfgs_train_loss": lbfgs_loss, "final_stage": final_stage,
            "history": adam_history, "adam_time": adam_time, "lbfgs_time": lbfgs_time,
            "total_time": adam_time + lbfgs_time}
