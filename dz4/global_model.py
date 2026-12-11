from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class HurdleGRU(nn.Module):
    def __init__(self, horizon, hidden):
        super().__init__()
        self.encoder = nn.GRU(3, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 10, hidden), nn.GELU(), nn.Linear(hidden, horizon * 3))
        self.horizon = horizon

    def forward(self, history, weekday, log_scale):
        sequence = torch.cat([history.unsqueeze(-1), weekday], dim=-1)
        _, state = self.encoder(sequence)
        week_profile = history.reshape(len(history), -1, 7).mean(dim=1)
        activity = (history > 0).float().mean(dim=1)
        mean = history.mean(dim=1)
        features = torch.cat([state[-1], week_profile, torch.stack([activity, mean, log_scale], dim=1)], dim=1)
        raw = self.head(features).reshape(-1, self.horizon, 3)
        zero_logit, log_mean, raw_scale = raw.unbind(-1)
        log_std = 0.1 + F.softplus(raw_scale)
        return torch.stack([zero_logit, log_mean, log_std], dim=-1)

    def quantiles(self, history, weekday, log_scale, probabilities):
        zero_logit, log_mean, log_std = self(history, weekday, log_scale).unbind(-1)
        p_zero = torch.sigmoid(zero_logit).unsqueeze(-1)
        positive_q = ((probabilities - p_zero) / (1 - p_zero).clamp_min(1e-6)).clamp(1e-6, 1 - 1e-6)
        values = (log_mean.unsqueeze(-1) + log_std.unsqueeze(-1) * torch.special.ndtri(positive_q)).exp()
        min_positive = (-log_scale).exp()[:, None, None]
        return torch.where(probabilities <= p_zero, 0, torch.maximum(values, min_positive))


class ForecastWindows:
    def __init__(self, panel, context, horizon):
        self.scales = panel.products['scale'].to_numpy(dtype=np.float32)
        self.log_scales = np.log(self.scales)
        self.values = panel.values / self.scales[:, None]
        self.weekday = panel.weekday
        self.context = np.arange(-context, 0)
        self.horizon = np.arange(horizon)

    def batch(self, origins, products):
        past = origins[:, None] + self.context
        future = origins[:, None] + self.horizon
        history = self.values[products[:, None], past]
        weekday = self.weekday[past]
        log_scale = self.log_scales[products]
        labels = self.values[products[:, None], future]
        inputs = tuple(torch.from_numpy(array) for array in (history, weekday, log_scale))
        return inputs, torch.from_numpy(labels)

    def pairs(self, origins):
        return np.repeat(origins, len(self.scales)), np.tile(np.arange(len(self.scales)), len(origins))


def fit_model(model, windows, train_origins, validation_origins, loss_fn, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    rng = np.random.default_rng(config['seed'])
    batch_size = config['batch_size']
    train_dates, train_items = windows.pairs(train_origins)
    val_dates, val_items = windows.pairs(validation_origins)
    best_loss, best_state, wait = float('inf'), None, 0
    history = []
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        order = rng.permutation(len(train_dates))
        total_train = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            inputs, labels = windows.batch(train_dates[idx], train_items[idx])
            loss = loss_fn(model(*inputs), labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total_train += loss.item() * len(idx)
        model.eval()
        total_val = 0.0
        with torch.inference_mode():
            for start in range(0, len(val_dates), batch_size):
                part = slice(start, start + batch_size)
                inputs, labels = windows.batch(val_dates[part], val_items[part])
                total_val += loss_fn(model(*inputs), labels).item() * len(labels)
        val_loss = total_val / len(val_dates)
        history.append((epoch, total_train / len(train_dates), val_loss))
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= config['patience']:
                break
    model.load_state_dict(best_state)
    return history


def predict(model, windows, origins, batch_size, output=None):
    dates, items = windows.pairs(origins)
    model.eval()
    forecast = model if output is None else output
    batches = []
    with torch.inference_mode():
        for start in range(0, len(dates), batch_size):
            part = slice(start, start + batch_size)
            inputs, _ = windows.batch(dates[part], items[part])
            batches.append(forecast(*inputs).numpy())
    forecasts = np.concatenate(batches)
    scale_shape = (-1,) + (1,) * (forecasts.ndim - 1)
    forecasts *= windows.scales[items].reshape(scale_shape)
    return forecasts.reshape(len(origins), len(windows.scales), *forecasts.shape[1:])


def hurdle_loss(prediction, actual):
    zero_logit, log_mean, log_std = prediction.unbind(-1)
    is_zero = actual.eq(0)
    zero_loss = F.binary_cross_entropy_with_logits(zero_logit, is_zero.float(), reduction='none')
    residual = (actual.clamp_min(1e-8).log() - log_mean) / log_std
    positive_loss = (0.5 * residual.square() + log_std.log()).masked_fill(is_zero, 0)
    return (zero_loss + positive_loss).mean()
