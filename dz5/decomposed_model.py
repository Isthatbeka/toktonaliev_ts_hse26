import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class DecomposedLinear(nn.Module):
    def __init__(self, context, horizon, moving_average=7, period=7):
        super().__init__()
        if moving_average % 2 == 0 or context % period:
            raise ValueError('Нужно нечётное окно сглаживания и целое число периодов в контексте')
        self.window = moving_average
        self.period = period
        self.slow_head = nn.Linear(context, 2)
        self.weekly_head = nn.Linear(period, period, bias=False)
        self.register_buffer('steps', torch.linspace(0, 1, horizon))
        self.register_buffer('phase', torch.arange(horizon) % period)
        with torch.no_grad():
            self.slow_head.weight.zero_()
            self.slow_head.weight[0, -period:] = 1 / period
            self.slow_head.bias.zero_()
            self.weekly_head.weight.copy_(torch.eye(period) * 0.25)

    def components(self, history):
        padding = self.window // 2
        padded = F.pad(history.unsqueeze(1), (padding, padding), mode='replicate')
        smooth = F.avg_pool1d(padded, self.window, stride=1).squeeze(1)
        level, slope = self.slow_head(smooth).unbind(-1)
        slow = F.softplus(level[:, None] + slope[:, None] * self.steps)

        residual = (history - smooth).reshape(len(history), -1, self.period).mean(dim=1)
        cycle = self.weekly_head(residual)
        cycle = cycle - cycle.mean(dim=-1, keepdim=True)
        weekly = cycle[:, self.phase]

        total = slow + weekly
        correction = (-total).clamp_min(0)
        return torch.stack([slow, weekly, correction], dim=-1)

    def forward(self, history, weekday, log_scale):
        return self.components(history).sum(dim=-1)


def point_scores(results, groups):
    scored = results.assign(mae=(results['actual'] - results['forecast']).abs())
    scored['mase'] = scored['mae'] / scored['mase_scale'].replace(0, np.nan)
    return scored.groupby(groups, sort=False, observed=True)[['mae', 'mase']].mean()


def illustration_cases(panel, forecasts, horizon):
    train_end = panel.validation_origins[0]
    first, last = panel.test_origins[[0, -1]]
    rows = []
    checks = pd.DataFrame(index=panel.products.index)
    values = panel.values
    checks['zero_share'] = panel.products['zero_share']
    checks['group'] = panel.products['group']
    checks['scale'] = panel.products['scale']
    checks['future_peak'] = values[:, last:last + horizon].max(axis=1)
    checks['future_zero_share'] = (values[:, last:last + horizon] == 0).mean(axis=1)
    checks['past_mean'] = values[:, last - horizon:last].mean(axis=1)
    checks['future_mean'] = values[:, last:last + horizon].mean(axis=1)
    checks['level_ratio'] = (checks['future_mean'] + 1) / (checks['past_mean'] + 1)
    historical = panel.sales.iloc[:, :train_end]
    checks['past_p90'] = historical.where(historical > 0).quantile(0.9, axis=1)

    regular = checks.loc[checks['group'].eq('Регулярные') & checks['level_ratio'].between(0.75, 1.3)]
    regular = regular.loc[(regular['zero_share'] - regular['zero_share'].median()).abs().idxmin()]
    rare = checks.loc[checks['group'].eq('Редкие') & checks['future_zero_share'].ge(0.8)]
    rare = rare.loc[(rare['zero_share'] - rare['zero_share'].median()).abs().idxmin()]
    spikes = checks.loc[checks['group'].eq('Промежуточные') & checks['past_mean'].ge(2)]
    spikes = spikes.loc[(spikes['future_peak'] / spikes['past_p90'].clip(lower=1)).idxmax()]

    for label, item in [('Стабильный спрос', regular), ('Преимущественно нули', rare), ('Всплеск', spikes)]:
        for origin in [first, last]:
            date = panel.sales.columns[origin - 1]
            block = forecasts.loc[forecasts['origin'].eq(date) & forecasts['StockCode'].eq(item.name)]
            rows.append({
                'пример': label, 'StockCode': item.name, 'origin': date,
                'доля нулей train': item['zero_share'],
                'факт за окно': block['actual'].sum(), 'максимум за день': block['actual'].max(),
                'прогноз за окно': block['forecast'].sum(), 'средний уровень': block['slow'].mean(),
                'размах недельной части': np.ptp(block['weekly']),
                'макс. поправка': block['correction'].max(),
            })
    return pd.DataFrame(rows)
