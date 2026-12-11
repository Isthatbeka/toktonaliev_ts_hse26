from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import ExponentialSmoothing


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dz1'))
from ts_utils import load_data


def build_hierarchy(path, test_weeks=16, products_per_country=5, anchor='85099B'):
    raw = load_data(path)
    days = raw['InvoiceDate'].dt.normalize()
    first, last = days.min(), days.max() - pd.Timedelta(days=1)
    weeks = pd.period_range(first, last, freq='W-SUN')
    weeks = weeks[(weeks.start_time >= first) & (weeks.end_time.normalize() <= last)]
    rows = raw.loc[
        raw['StockCode'].str.fullmatch(r'\d{5}[A-Z]{0,2}', na=False)
        & ~raw['InvoiceNo'].str.startswith('C', na=False)
        & raw['Quantity'].gt(0) & raw['UnitPrice'].gt(0),
        ['Country', 'StockCode', 'Quantity'],
    ].copy()
    rows['week'] = days.loc[rows.index].dt.to_period('W-SUN')
    rows = rows[rows['week'].isin(weeks)]
    train = rows[rows['week'] < weeks[-test_weeks]]
    countries = train.groupby('Country')['Quantity'].sum().nlargest(3).index

    leaves = []
    for country in countries:
        volumes = train.loc[train['Country'].eq(country)].groupby('StockCode')['Quantity'].sum()
        products = volumes.nlargest(products_per_country).index.tolist()
        if anchor in volumes and anchor not in products:
            products[-1] = anchor
        leaves.extend((country, product) for product in products)

    nodes = [('Всего', '')] + [(country, '') for country in countries] + leaves
    labels = [f'{country} / {product}' if product else country for country, product in nodes]
    summing = np.zeros((len(nodes), len(leaves)), dtype=int)
    summing[0] = 1
    for i, country in enumerate(countries, start=1):
        summing[i] = [leaf_country == country for leaf_country, _ in leaves]
    summing[-len(leaves):] = np.eye(len(leaves), dtype=int)

    bottom = rows.groupby(['week', 'Country', 'StockCode'])['Quantity'].sum().unstack([1, 2])
    bottom = bottom.reindex(index=weeks, columns=pd.MultiIndex.from_tuples(leaves)).fillna(0)
    series = pd.DataFrame(bottom.to_numpy(dtype=np.int64) @ summing.T, index=weeks.start_time, columns=labels)
    series.index.name = 'week'
    direct = rows.merge(pd.DataFrame(leaves, columns=['Country', 'StockCode']))
    country_totals = direct.groupby(['week', 'Country'])['Quantity'].sum().unstack()
    country_totals = country_totals.reindex(index=weeks, columns=countries).fillna(0)
    np.testing.assert_array_equal(series[countries].to_numpy(), country_totals.to_numpy())
    np.testing.assert_array_equal(series['Всего'].to_numpy(), country_totals.sum(axis=1).to_numpy())

    structure = pd.DataFrame(nodes, columns=['country', 'product'], index=labels)
    structure['level'] = ['Всего'] + ['Страна'] * len(countries) + ['Товар'] * len(leaves)
    structure.index.name = 'node'
    return series, structure, summing


def base_forecast(history, horizon, method):
    forecasts = []
    for y in history.to_numpy().T:
        if method == 'AR':
            fitted = AutoReg(y, lags=[1, 2]).fit()
        elif method == 'ETS':
            model = ExponentialSmoothing(y, trend='add', damped_trend=True)
            fitted = model.fit(damping_trend=0.9, use_brute=False)
        else:
            raise ValueError(f'Неизвестный метод: {method}')
        forecasts.append(fitted.forecast(horizon))
    return np.maximum(np.column_stack(forecasts), 0)


def calibration_variance(train, first_origin=18):
    errors = []
    for origin in range(first_origin, len(train)):
        forecast = base_forecast(train.iloc[:origin], 1, 'ETS')[0]
        errors.append(train.iloc[origin].to_numpy() - forecast)
    variance = np.mean(np.square(errors), axis=0)
    return np.maximum(variance, 1)


def reconcile(forecasts, summing, variance):
    # Диагональный WLS с ограничением на неотрицательные прогнозы нижнего уровня.
    weights = 1 / np.sqrt(variance)
    weighted_matrix = summing * weights[:, None]
    bottom = np.stack([nnls(weighted_matrix, row * weights)[0] for row in forecasts])
    return aggregate_forecasts(bottom, summing)


def aggregate_forecasts(bottom, summing):
    return np.einsum('ht,nt->hn', bottom, summing)


def evaluate(series, structure, summing, test_weeks=16, horizon=4):
    test_start = len(series) - test_weeks
    variance = calibration_variance(series.iloc[:test_start])
    leaf_count = summing.shape[1]
    frames = []
    for origin in range(test_start, len(series) - horizon + 1, horizon):
        history = series.iloc[:origin]
        target = series.iloc[origin:origin + horizon]
        ets = base_forecast(history, horizon, 'ETS')
        forecasts = {
            'AR': base_forecast(history, horizon, 'AR'),
            'ETS': ets,
            'Bottom-up': aggregate_forecasts(ets[:, -leaf_count:], summing),
            'WLS': reconcile(ets, summing, variance),
        }
        for method, values in forecasts.items():
            residual = values - aggregate_forecasts(values[:, -leaf_count:], summing)
            if method in ('Bottom-up', 'WLS'):
                np.testing.assert_allclose(residual, 0, atol=1e-8)
            frame = pd.DataFrame({
                'method': method,
                'origin': history.index[-1],
                'week': target.index.repeat(len(structure)),
                'horizon': np.repeat(np.arange(1, horizon + 1), len(structure)),
                'node': np.tile(structure.index, horizon),
                'level': np.tile(structure['level'], horizon),
                'actual': target.to_numpy().ravel(),
                'forecast': values.ravel(),
                'aggregation_error': residual.ravel(),
            })
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(forecasts, groups):
    scored = forecasts.assign(abs_error=(forecasts['actual'] - forecasts['forecast']).abs())
    metrics = scored.groupby(groups, sort=False).agg(
        mae=('abs_error', 'mean'), absolute_error=('abs_error', 'sum'),
        volume=('actual', 'sum'),
        max_gap=('aggregation_error', lambda x: x.abs().max()),
    )
    metrics['wape_pct'] = 100 * metrics['absolute_error'] / metrics['volume'].replace(0, np.nan)
    return metrics[['mae', 'wape_pct', 'max_gap']]
