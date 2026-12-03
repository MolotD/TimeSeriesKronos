import copy
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from model import Kronos, KronosPredictor, KronosTokenizer
from tqdm import tqdm

from helpers import (
    Columns,
    drop_duplicate_datetime,
    drop_invalid_datetime,
    drop_invalid_ohlc,
    drop_nan_rows,
    drop_non_positive_prices,
    load,
    reset_index,
    run_steps,
    sort_by_datetime,
    to_kronos_general,
)


def _safe_path_deepcopy(
    self: Path,
    memo: dict[int, Any] | None = None,
) -> Path:
    """Обход рекурсии Path.__deepcopy__ на Python 3.14 (matplotlib < 3.10.7)."""
    if memo is None:
        memo = {}
    cls = self.__class__
    new = cls.__new__(cls)
    memo[id(self)] = new
    for key, value in self.__dict__.items():
        setattr(new, key, copy.deepcopy(value, memo))
    return new


matplotlib.path.Path.__deepcopy__ = _safe_path_deepcopy  # type: ignore[method-assign]

columns = Columns()
# data = load("/mnt/e/TradingViewData/SPX 1D_20_000.csv", columns)
data = load("/mnt/e/TradingViewData/SPX 1D_20_000.csv", columns)

steps = [
    drop_invalid_datetime,
    sort_by_datetime,
    drop_nan_rows,
    drop_invalid_ohlc,
    drop_non_positive_prices,
    drop_duplicate_datetime,
    reset_index,
]

data = run_steps(data, steps, columns)
data = to_kronos_general(data, columns)

# tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
# model = Kronos.from_pretrained("NeoQuasar/Kronos-base")

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

tokenizer.eval()
model.eval()

predictor = KronosPredictor(
    model,
    tokenizer,
    device="cpu",
    max_context=512,
)


def rolling_forecast_one_bar(
    kronos_df: pd.DataFrame,
    predictor: KronosPredictor,
    lookback: int = 200,
    start_index: int | None = None,
    end_index: int | None = None,
) -> pd.DataFrame:
    """
    Для каждого t от lookback до конца данных:
      - контекст: [t-lookback : t]
      - прогноз: 1 бар в момент t
      - сохраняет реальный и прогнозный close.

    Возвращает DataFrame: timestamp, actual_close, predicted_close.
    """
    ohlcv_cols = ["open", "high", "low", "close", "volume", "amount"]

    # t — индекс первого прогнозируемого бара
    start = start_index if start_index is not None else lookback
    end = end_index if end_index is not None else len(kronos_df)

    results = []
    for t in tqdm(range(start, end), desc="Rolling forecast"):
        # Контекст: lookback баров ДО t
        x_df = kronos_df.iloc[t - lookback : t][ohlcv_cols].reset_index(drop=True)
        x_ts = kronos_df["timestamps"].iloc[t - lookback : t].reset_index(drop=True)
        y_ts = kronos_df["timestamps"].iloc[t : t + 1].reset_index(drop=True)

        pred = predictor.predict(
            df=x_df,
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=1,
            T=0.6,
            top_p=0.5,
            sample_count=10,
            verbose=False,
        )

        results.append(
            {
                "timestamp": y_ts.iloc[0],
                "actual_close": float(kronos_df["close"].iloc[t]),
                "predicted_close": float(pred["close"].iloc[0]),
            }
        )

    return pd.DataFrame(results)


def rolling_forecast_one_candle(
    kronos_df: pd.DataFrame,
    predictor: KronosPredictor,
    lookback: int = 512,
    start_index: int | None = None,
    end_index: int | None = None,
) -> pd.DataFrame:
    """
    Для каждого t от lookback до конца данных:
      - контекст: [t-lookback : t]
      - прогноз: 1 бар в момент t
      - сохраняет реальный и прогнозный OHLC.

    Возвращает DataFrame:
        timestamp,
        actual_{open,high,low,close},
        predicted_{open,high,low,close}.
    """
    ohlcv_cols = ["open", "high", "low", "close", "volume", "amount"]
    ohlc_cols = ["open", "high", "low", "close"]

    start = start_index if start_index is not None else lookback
    end = end_index if end_index is not None else len(kronos_df)

    results = []
    for t in tqdm(range(start, end), desc="Rolling forecast"):
        x_df = kronos_df.iloc[t - lookback : t][ohlcv_cols].reset_index(drop=True)
        x_ts = kronos_df["timestamps"].iloc[t - lookback : t].reset_index(drop=True)
        y_ts = kronos_df["timestamps"].iloc[t : t + 1].reset_index(drop=True)

        pred = predictor.predict(
            df=x_df,
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=1,
            T=1,
            top_p=0.95,
            sample_count=1,
            verbose=False,
        )

        row: dict = {"timestamp": y_ts.iloc[0]}
        for col in ohlc_cols:
            row[f"actual_{col}"] = float(kronos_df[col].iloc[t])
            row[f"predicted_{col}"] = float(pred[col].iloc[0])
        results.append(row)

    return pd.DataFrame(results)


def scatter_forecast_over_time(
    result: pd.DataFrame,
    *,
    out_path: Path | str,
    dpi: int = 150,
    max_points: int | None = None,
) -> Path:
    """
    Точечный график по времени: для каждого timestamp — две точки
    (actual_close и predicted_close). Линий нет.

    max_points — взять только последние N точек (для длинных рядов).
    """
    if result.empty:
        raise ValueError("Пустой результат прогноза")

    sub = result.sort_values("timestamp").reset_index(drop=True)
    if max_points is not None and len(sub) > max_points:
        sub = sub.iloc[-max_points:].reset_index(drop=True)

    ts = sub["timestamp"]
    actual = sub["actual_close"]
    predicted = sub["predicted_close"]

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.scatter(
        ts, actual, s=14, color="black", alpha=0.65, label="Actual close", zorder=2
    )
    ax.scatter(
        ts,
        predicted,
        s=14,
        color="tab:orange",
        alpha=0.65,
        label="Predicted close (1-bar ahead)",
        zorder=3,
    )

    # # Опционально: вертикальные отрезки actual↔predicted — наглядно видно ошибку.
    for x, a, p in zip(ts, actual, predicted):
        ax.plot([x, x], [a, p], color="gray", linewidth=0.4, alpha=0.35, zorder=1)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
    )

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Close")
    ax.set_title(f"Kronos 1-bar forecast over time (n={len(sub)})")
    ax.grid(alpha=0.3)
    ax.legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def candle_forecast_over_time(
    result: pd.DataFrame,
    *,
    out_path: Path | str,
    dpi: int = 150,
    max_points: int | None = None,
) -> Path:
    if result.empty:
        raise ValueError("Пустой результат прогноза")

    sub = result.sort_values("timestamp").reset_index(drop=True)
    if max_points is not None and len(sub) > max_points:
        sub = sub.iloc[-max_points:].reset_index(drop=True)

    po = sub["predicted_open"].to_numpy(dtype=float)
    ph = sub["predicted_high"].to_numpy(dtype=float)
    pl = sub["predicted_low"].to_numpy(dtype=float)
    pc = sub["predicted_close"].to_numpy(dtype=float)
    ao = sub["actual_open"].to_numpy(dtype=float)
    ah = sub["actual_high"].to_numpy(dtype=float)
    al = sub["actual_low"].to_numpy(dtype=float)
    ac = sub["actual_close"].to_numpy(dtype=float)
    timestamps = pd.to_datetime(sub["timestamp"]).to_numpy()

    fig, ax = plt.subplots(figsize=(16, 6))

    for i in range(len(sub)):
        x = float(i)

        # 1) Реальная свеча — обычная заливка, ниже
        actual_color = "#9e9e9e" if ac[i] >= ao[i] else "#616161"
        _draw_candle(
            ax,
            x,
            ao[i],
            ah[i],
            al[i],
            ac[i],
            actual_color,
            filled=True,
            width=0.7,
            body_linewidth=0.4,
            wick_linewidth=0.9,
            alpha=0.85,
            zorder=2,
        )

        # 2) Прогнозная свеча — тонкий контур сверху, на той же x
        pred_color = "#1e88e5" if pc[i] >= po[i] else "#e53935"
        _draw_candle(
            ax,
            x,
            po[i],
            ph[i],
            pl[i],
            pc[i],
            pred_color,
            filled=False,
            width=0.55,  # чуть уже реальной
            body_linewidth=1.4,  # заметно толще обычного контура
            wick_linewidth=1.2,
            alpha=0.95,
            zorder=4,
        )

    step = max(1, len(sub) // 10)
    tick_pos = list(range(0, len(sub), step))
    tick_lbl = [pd.Timestamp(timestamps[i]).strftime("%Y-%m-%d") for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=30, ha="right", fontsize=8)
    ax.set_xlim(-1, len(sub))

    handles = [
        Rectangle(
            (0, 0), 1, 1, facecolor="#9e9e9e", edgecolor="#616161", label="actual (up)"
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="#616161",
            edgecolor="#616161",
            label="actual (down)",
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="none",
            edgecolor="#1e88e5",
            linewidth=1.6,
            label="predicted (up)",
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor="none",
            edgecolor="#e53935",
            linewidth=1.6,
            label="predicted (down)",
        ),
    ]
    ax.legend(handles=handles, loc="best", fontsize=9)

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Price")
    ax.set_title(f"Kronos 1-bar forecast — OHLC candles (n={len(sub)})")
    ax.grid(alpha=0.3)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _draw_candle(
    ax,
    x: float,
    o: float,
    h: float,
    l: float,
    c: float,
    color: str,
    *,
    filled: bool,
    width: float = 0.35,
    body_linewidth: float = 0.4,
    wick_linewidth: float = 0.7,
    alpha: float = 0.9,
    zorder: int = 3,
) -> None:
    """Рисует одну свечу: тень + тело."""
    body_bottom, body_top = min(o, c), max(o, c)
    height = body_top - body_bottom
    if height <= 0:
        height = max((h - l) * 1e-3, 1e-9)

    if filled:
        ax.add_patch(
            Rectangle(
                (x - width / 2, body_bottom),
                width,
                height,
                facecolor=color,
                edgecolor=color,
                linewidth=body_linewidth,
                alpha=alpha,
                zorder=zorder,
            )
        )
        wick_color = color
    else:
        ax.add_patch(
            Rectangle(
                (x - width / 2, body_bottom),
                width,
                height,
                facecolor="none",
                edgecolor=color,
                linewidth=body_linewidth,
                alpha=alpha,
                zorder=zorder,
            )
        )
        wick_color = color

    ax.plot(
        [x, x],
        [l, h],
        color=wick_color,
        linewidth=wick_linewidth,
        alpha=alpha,
        zorder=zorder - 1,
    )


def rolling_forecast_multi_horizon(
    kronos_df: pd.DataFrame,
    predictor: KronosPredictor,
    lookback: int = 512,
    horizon: int = 14,
    start_index: int | None = None,
    end_index: int | None = None,
) -> pd.DataFrame:
    """
    Для каждого якоря t от start до end:
      - контекст: [t-lookback : t]
      - прогноз: horizon баров вперёд (target-индексы t, t+1, ..., t+horizon-1)

    Возвращает длинный DataFrame:
        anchor_index, anchor_time,
        target_index, target_time,
        horizon,          # 1..horizon — «на сколько баров вперёд сделан прогноз»
        actual_close,
        predicted_close
    """
    ohlcv_cols = ["open", "high", "low", "close", "volume", "amount"]

    start = start_index if start_index is not None else lookback
    max_end = len(kronos_df) - horizon + 1
    end = end_index if end_index is not None else max_end
    end = min(end, max_end)

    results = []
    for t in tqdm(range(start, end), desc=f"Rolling {horizon}-bar forecast"):
        x_df = kronos_df.iloc[t - lookback : t][ohlcv_cols].reset_index(drop=True)
        x_ts = kronos_df["timestamps"].iloc[t - lookback : t].reset_index(drop=True)
        y_ts = kronos_df["timestamps"].iloc[t : t + horizon].reset_index(drop=True)

        pred = predictor.predict(
            df=x_df,
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=horizon,
            T=0.6,
            top_p=0.5,
            sample_count=10,
            verbose=False,
        )

        for h in range(horizon):
            results.append(
                {
                    "anchor_index": t,
                    "anchor_time": x_ts.iloc[-1],
                    "target_index": t + h,
                    "target_time": y_ts.iloc[h],
                    "horizon": h + 1,
                    "actual_close": float(kronos_df["close"].iloc[t + h]),
                    "predicted_close": float(pred["close"].iloc[h]),
                }
            )

    return pd.DataFrame(results)


HORIZON_COLORS = [
    "#e6194B",  # h=1  красный
    "#4363d8",  # h=2  синий
    "#3cb44b",  # h=3  зелёный
    "#f58231",  # h=4  оранжевый
    "#911eb4",  # h=5  фиолетовый
    "#42d4f4",  # h=6  голубой
    "#f032e6",  # h=7  маджента
    "#bfef45",  # h=8  салатовый
    "#fabed4",  # h=9  розовый
    "#469990",  # h=10 тёмно-бирюзовый
    "#dcbeff",  # h=11 светло-сиреневый
    "#9A6324",  # h=12 коричневый
    "#fffac8",  # h=13 бледно-жёлтый
    "#800000",  # h=14 бордовый
]


def plot_multi_horizon_forecast(
    result: pd.DataFrame,
    *,
    out_path: Path | str,
    horizon: int = 14,
    dpi: int = 150,
    max_points: int | None = None,
    point_size: int = 22,
    marker: str = "o",
    use_lines: bool = False,
) -> Path:
    """
    Реальные close — чёрные точки.
    Прогнозы — 14 дискретных цветов, по одному на каждый горизонт h=1..14.
    """
    if result.empty:
        raise ValueError("Пустой результат прогноза")
    if horizon > len(HORIZON_COLORS):
        raise ValueError(f"Палитра содержит только {len(HORIZON_COLORS)} цветов")

    actual_df = (
        result[["target_time", "actual_close"]]
        .drop_duplicates("target_time")
        .sort_values("target_time")
        .reset_index(drop=True)
    )

    if max_points is not None and len(actual_df) > max_points:
        cutoff = actual_df["target_time"].iloc[-max_points]
        actual_df = actual_df[actual_df["target_time"] >= cutoff].reset_index(drop=True)
        result = result[result["target_time"] >= cutoff].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(18, 7))

    # Реальные close — чёрные, чуть крупнее и поверх всего
    ax.scatter(
        actual_df["target_time"],
        actual_df["actual_close"],
        s=point_size + 10,
        color="black",
        alpha=0.95,
        label="Actual close",
        zorder=10,
    )

    # Прогнозы — по цвету на каждый h
    for h in range(1, horizon + 1):
        df_h = result[result["horizon"] == h]
        color = HORIZON_COLORS[h - 1]

        if use_lines:
            ax.plot(
                df_h["target_time"],
                df_h["predicted_close"],
                color=color,
                marker=marker,
                markersize=3,
                linewidth=0.6,
                alpha=0.55,
                label=f"h={h}",
                zorder=3 + h,  # чтобы дальние горизонты были поверх
            )
        else:
            ax.scatter(
                df_h["target_time"],
                df_h["predicted_close"],
                s=point_size,
                color=color,
                alpha=0.75,
                label=f"h={h}",
                marker=marker,
                zorder=3 + h,
            )

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax.xaxis.get_major_locator())
    )
    ax.set_xlabel("Target timestamp")
    ax.set_ylabel("Close")
    ax.set_title(
        f"Kronos {horizon}-bar forecast vs actual "
        f"(anchors={result['anchor_index'].nunique()})"
    )
    ax.grid(alpha=0.3)

    # Легенда в 2 колонки, с «жирными» маркерами для читаемости
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=8,
        framealpha=0.9,
        markerscale=1.8,
        bbox_to_anchor=(1.005, 1.0),
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


# result = rolling_forecast_one_bar(
#     data,
#     predictor,
#     lookback=512,
#     start_index=10_000,
#     end_index=10_100,
# )
# print(result.head())
# scatter_forecast_over_time(result, out_path="figures/time_h1.png")

# result = rolling_forecast_one_bar_ohlc(
#     data,
#     predictor,
#     lookback=512,
#     start_index=10_000,
#     end_index=10_100,
# )
# print(result.head())
# candle_forecast_over_time(result, out_path="figures/time_candles_h1.png")


result14 = rolling_forecast_multi_horizon(
    data,
    predictor,
    lookback=512,
    horizon=1,
    start_index=15_000,
    end_index=15_100,
)
print(result14.head())

result14["error"] = result14["predicted_close"] - result14["actual_close"]
result14["abs_error"] = result14["error"].abs()
result14["sq_error"] = result14["error"] ** 2

per_horizon = (
    result14.groupby("horizon")
    .agg(
        mae=("abs_error", "mean"),
        rmse=("sq_error", lambda x: (x.mean()) ** 0.5),
        n=("error", "size"),
    )
    .reset_index()
)
print(per_horizon.to_string(index=False))

plot_multi_horizon_forecast(
    result14,
    out_path="figures/time_h14.png",
    horizon=1,
)
