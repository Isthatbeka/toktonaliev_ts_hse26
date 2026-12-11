import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RETAIL = HERE.parent / 'dz1' / 'Online Retail.xlsx'
GROUPS = ('Регулярные', 'Промежуточные', 'Редкие')


@dataclass
class DemandPanel:
    sales: pd.DataFrame
    products: pd.DataFrame
    weekday: np.ndarray
    train_origins: np.ndarray
    validation_origins: np.ndarray
    test_origins: np.ndarray

    @property
    def values(self):
        return self.sales.to_numpy(dtype=np.float32)


def load_config(path=HERE / 'config.json'):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare_panel(config, path=RETAIL):
    columns = ['InvoiceNo', 'StockCode', 'InvoiceDate', 'Quantity', 'UnitPrice']
    raw = pd.read_excel(path, usecols=columns, dtype={'InvoiceNo': str, 'StockCode': str})
    raw['StockCode'] = raw['StockCode'].str.strip()
    date = raw['InvoiceDate'].dt.normalize()
    dates = pd.date_range(date.min(), date.max() - pd.Timedelta(days=1), name='date')
    sales = raw.loc[
        date.isin(dates) & raw['StockCode'].str.fullmatch(r'\d{5}[A-Z]{0,2}', na=False)
        & ~raw['InvoiceNo'].str.startswith('C', na=False)
        & raw['Quantity'].gt(0) & raw['UnitPrice'].gt(0)
    ].assign(date=date)
    panel = sales.groupby(['StockCode', 'date'])['Quantity'].sum().unstack(fill_value=0)
    panel = panel.reindex(columns=dates, fill_value=0).astype(np.float32)

    train_end = dates.get_loc(pd.Timestamp(config['validation_start']))
    validation_end = dates.get_loc(pd.Timestamp(config['test_start']))
    context, horizon, step = (config[k] for k in ('context', 'horizon', 'origin_step'))
    train = panel.iloc[:, :train_end]
    active_days = train.gt(0).sum(axis=1)
    eligible = active_days >= config['min_active_days']
    panel, train, active_days = panel.loc[eligible], train.loc[eligible], active_days.loc[eligible]
    zero_share = 1 - active_days / train_end
    weekday_angle = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    weekday = np.column_stack([np.sin(weekday_angle), np.cos(weekday_angle)]).astype(np.float32)
    naive_error = np.abs(train.to_numpy()[:, 7:] - train.to_numpy()[:, :-7]).mean(axis=1)
    products = pd.DataFrame({
        'active_days': active_days,
        'zero_share': zero_share,
        'group': pd.cut(zero_share, [-np.inf, *config['zero_share_bounds'], np.inf], labels=GROUPS),
        'train_mean': train.mean(axis=1),
        'scale': train.mean(axis=1).clip(lower=1),
        'mase_scale': naive_error,
    })
    products.attrs['available_products'] = len(eligible)
    return DemandPanel(
        panel, products, weekday,
        np.arange(context, train_end - horizon + 1, config['train_stride']),
        np.arange(train_end, validation_end - horizon + 1, step),
        np.arange(validation_end, len(dates) - horizon + 1, step),
    )


def weekly_baseline(panel, config, quantiles):
    horizon = config['horizon']
    train_end = panel.validation_origins[0]
    week = np.arange(horizon) % 7 - 7
    steps = np.arange(horizon)
    calibration_dates = np.arange(max(7, train_end - config['baseline_history']), train_end - horizon + 1)
    values = panel.values
    calibration = values[:, calibration_dates[:, None] + steps] - values[:, calibration_dates[:, None] + week]
    residual_quantiles = np.quantile(calibration, quantiles, axis=1).transpose(1, 2, 0)
    seasonal = values[:, panel.test_origins[:, None] + week].transpose(1, 0, 2)
    return np.maximum(seasonal[..., None] + residual_quantiles[None, ...], 0)


def forecast_index(panel, origins, horizon):
    dates = panel.sales.columns.to_numpy()
    products = panel.products
    shape = (len(origins), len(products), horizon)
    steps = np.arange(horizon)
    return pd.DataFrame({
        'StockCode': np.broadcast_to(products.index.to_numpy()[None, :, None], shape).ravel(),
        'group': np.broadcast_to(products['group'].to_numpy()[None, :, None], shape).ravel(),
        'origin': np.broadcast_to(dates[origins - 1, None, None], shape).ravel(),
        'date': np.broadcast_to(dates[origins[:, None] + steps][:, None, :], shape).ravel(),
        'horizon': np.broadcast_to(steps + 1, shape).ravel(),
        'actual': panel.values[:, origins[:, None] + steps].transpose(1, 0, 2).ravel(),
    })


def probabilistic_scores(results, groups):
    scored = results.copy()
    for label, q in zip(['P10', 'P50', 'P90'], [0.1, 0.5, 0.9]):
        error = scored['actual'] - scored[label]
        scored[f'Pinball {label}'] = np.maximum(q * error, (q - 1) * error)
    scored['MAE'] = (scored['actual'] - scored['P50']).abs()
    scored['Coverage, %'] = 100 * scored['actual'].between(scored['P10'], scored['P90'])
    scored['Ширина'] = scored['P90'] - scored['P10']
    metrics = ['MAE', 'Pinball P10', 'Pinball P50', 'Pinball P90', 'Coverage, %', 'Ширина']
    return scored.groupby(groups, sort=False, observed=True)[metrics].mean()
