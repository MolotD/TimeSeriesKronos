import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta_classic as ta
from pandas._typing import DropKeep

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)


@dataclass(frozen=True)
class Columns:
    datetime: str = "datetime"
    symbol: str = "symbol"
    period: str = "period"
    open: str = "open"
    high: str = "high"
    low: str = "low"
    close: str = "close"
    volume: str = "volume"

    @property
    def ohlc(self) -> list[str]:
        """Колонки цен OHLC."""
        return [self.open, self.high, self.low, self.close]

    @property
    def numeric(self) -> list[str]:
        """Числовые колонки."""
        return [*self.ohlc, self.volume]

    @property
    def required(self) -> list[str]:
        """Обязательные колонки сырых данных."""
        return [self.datetime, self.symbol, self.period, *self.ohlc, self.volume]

    @property
    def features(self) -> list[str]:
        """Колонки лог-отношений цен."""
        return [f"{column}_log_ratio" for column in self.ohlc]


def read_csv(
    path: Path,
    columns: Columns,
    *,
    sep: str = ",",
    encoding: str | None = None,
    datetime_format: str | None = None,
    mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    CSV с разделителем sep.
    mapping: {имя_в_файле: имя_атрибута_Layout}, например {"Date": "datetime"}.
    Если mapping не задан — колонки уже названы так, как в Layout.
    """
    df = pd.read_csv(path, sep=sep, encoding=encoding)

    if mapping:
        df = df.rename(
            columns={raw: getattr(columns, attr) for raw, attr in mapping.items()}
        )

    if columns.datetime not in df.columns:
        raise ValueError(f"В CSV отсутствует '{columns.datetime}'")

    df[columns.datetime] = pd.to_datetime(
        df[columns.datetime],
        format=datetime_format,
        errors="coerce",
    )
    return df


def read_txt(path: Path, columns: Columns) -> pd.DataFrame:
    """
    Фиксированный TXT-формат:
        TICKER PER DTYYYYMMDD TIME OPEN HIGH LOW CLOSE VOL OPENINT
    без строки заголовка (skiprows=1), DATE + TIME => одна колонка datetime.
    """
    df = pd.read_csv(
        path,
        header=None,
        skiprows=1,
        names=[
            "symbol",
            "period",
            "date",
            "time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "openint",
        ],
        dtype={"date": str, "time": str},
    )
    date_str = df["date"].fillna("").astype(str)
    time_str = df["time"].fillna("").astype(str).str.zfill(6)
    df[columns.datetime] = pd.to_datetime(
        date_str + " " + time_str,
        format="%Y%m%d %H%M%S",
        errors="coerce",
    )
    return df


READERS: dict[str, Callable[[Path, Columns], pd.DataFrame]] = {
    ".csv": read_csv,
    ".txt": read_txt,
}


def load(
    path: Path | str,
    layout: Columns,
    *,
    readers: dict[str, Callable[[Path, Columns], pd.DataFrame]] = READERS,
) -> pd.DataFrame:
    """
    Читает файл выбранным reader'ом, проверяет схему, приводит типы,
    возвращает DataFrame строго с колонками layout.output.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Нет reader'а для {path.suffix}. Доступно: {list(readers)}")

    df = reader(path, layout)

    missing = [column for column in layout.required if column not in df.columns]
    if missing:
        raise KeyError(f"Отсутствуют колонки: {missing}")

    df[layout.numeric] = df[layout.numeric].apply(pd.to_numeric, errors="coerce")
    df[layout.numeric] = df[layout.numeric].replace([np.inf, -np.inf], np.nan)

    return df[layout.required]


def drop_invalid_datetime(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    """Убирает строки, где datetime не распознался (NaT)."""
    return df.dropna(subset=[layout.datetime])


def sort_by_datetime(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    """Сорировка по datetime"""
    return df.sort_values(layout.datetime, kind="mergesort")


def drop_nan_rows(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    """Убирает строки с NaN в любой из колонок layout.output."""
    return df.dropna(subset=layout.required)


def drop_invalid_ohlc(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    """Убирает строки с неверными OHLC."""
    prices = df[layout.ohlc]
    bad = (
        (prices[layout.high] < prices[layout.low])
        | (prices[layout.high] < prices[layout.open])
        | (prices[layout.high] < prices[layout.close])
        | (prices[layout.low] > prices[layout.open])
        | (prices[layout.low] > prices[layout.close])
    )
    return df[~bad]


def drop_non_positive_prices(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    """Цены > 0. Обязательно, если дальше считать log-отношения."""
    return df[(df[layout.ohlc] > 0).all(axis=1)]


def drop_duplicate_datetime(
    df: pd.DataFrame,
    layout: Columns,
    *,
    keep: DropKeep = "last",
) -> pd.DataFrame:
    """
    Сортирует по datetime и удаляет дубли по datetime за один проход.
    """
    df = df.sort_values(layout.datetime, kind="mergesort")
    return df.drop_duplicates(subset=[layout.datetime], keep=keep)


def reset_index(df: pd.DataFrame, layout: Columns) -> pd.DataFrame:
    return df.reset_index(drop=True)


def run_steps(
    data: pd.DataFrame,
    steps: Sequence[Callable[[pd.DataFrame, Columns], pd.DataFrame]],
    columns: Columns,
) -> pd.DataFrame:
    """Применяет шаги по порядку и печатает, сколько строк удалил каждый шаг.

    Raises:
        KeyError: шагу не хватает колонок.
        ValueError: данные не проходят проверки шага.
    """
    print(f"{'step':25s} {'before':>10s} {'after':>10s} {'removed':>10s}")

    for step in steps:
        rows_before = len(data)
        data = step(data, columns)
        rows_removed = rows_before - len(data)
        print(
            f"{step.__name__:25s} {rows_before:>10_} {len(data):>10_} {rows_removed:>10_}"
        )

    return data


def to_kronos_general(df: pd.DataFrame, columns: Columns) -> pd.DataFrame:
    kronos_columns = ("timestamps", "open", "high", "low", "close", "volume", "amount")

    """
    Приводит df к формату Kronos.

    Kronos ожидает колонки:
        timestamps, open, high, low, close, volume, amount
    volume и amount опциональны в исходных данных — если их нет, ставим 0.
    """
    rename = {
        columns.datetime: "timestamps",
        columns.open: "open",
        columns.high: "high",
        columns.low: "low",
        columns.close: "close",
        columns.volume: "volume",
    }
    missing = [column for column in rename if column not in df.columns]
    if missing:
        raise KeyError(f"Для Kronos отсутствуют колонки: {missing}")

    result = df.rename(columns=rename)
    if "amount" not in result.columns:
        result = result.assign(amount=0.0)

    return result[list(kronos_columns)].reset_index(drop=True)


def load_csv(
    path: str,
    *,
    datetime_format: str | None = None,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """
    Загружает, валидирует и очищает OHLCV-CSV формата:
        datetime,symbol,period,open,high,low,close,volume
    """
    df = pd.read_csv(path)

    required = {"datetime", "symbol", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"В CSV отсутствуют колонки: {sorted(missing)}")

    initial_len = len(df)
    prev = initial_len
    dropped: list[tuple[str, int]] = []

    def _step(name: str, new_len: int) -> None:
        nonlocal prev
        dropped.append((name, prev - new_len))
        prev = new_len

    # 1. datetime
    df["datetime"] = pd.to_datetime(
        df["datetime"], format=datetime_format, errors="coerce"
    )
    df = df.dropna(subset=["datetime"])
    _step("невалидный datetime", len(df))

    # 2. Числовые колонки
    if "volume" not in df.columns:
        df["volume"] = 0.0
    ohlcv = ["open", "high", "low", "close", "volume"]
    df[ohlcv] = (
        df[ohlcv]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    df = df.dropna(subset=[*ohlcv, "symbol"])
    _step("нечисловые OHLCV / пустой symbol", len(df))

    # 3. Валидность OHLC
    df = df[
        (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
    ]
    _step("невалидные OHLC (high/low вне диапазона)", len(df))

    # 4. Положительные цены
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    _step("неположительные цены", len(df))

    # 5. Дедупликация + 6. сортировка
    df = df.sort_values(["symbol", "datetime"], kind="mergesort")
    if drop_duplicates:
        df = df.drop_duplicates(subset=["symbol", "datetime"], keep="last")
        _step("дубликаты (symbol, datetime)", len(df))

    df = df.reset_index(drop=True)

    total_dropped = initial_len - len(df)

    logger.info(
        "Загружено %s\nоставлено %s\nотброшено %s\nпериод: %s \n\t%s",
        f"{initial_len:_}",
        f"{len(df):_}",
        f"{total_dropped:_}",
        df["datetime"].min(),
        df["datetime"].max(),
    )
    for name, count in dropped:
        logger.info("• %-45s %s", name, f"{count:_}")
    logger.info("")
    return df


def to_kronos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вход  (контракт load_csv): datetime, symbol, period, open, high, low, close, volume
    Выход (контракт Kronos) : timestamp, symbol, open, high, low, close, volume, amount

    period отбрасывается, amount добавляется нулём.
    """
    columns = [
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]

    df = df.rename(columns={"datetime": "timestamp"})
    if "amount" not in df.columns:
        df = df.assign(amount=0.0)

    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise KeyError(f"Для Kronos отсутствуют колонки: {missing}")

    return df[columns].reset_index(drop=True)


"""
Контракт:
    Вход:  DataFrame [symbol, timestamp, open, high, low, close, volume[, amount]]
    Выход: DataFrame [symbol, timestamp, f_*]

    Без look-ahead, без нормализации. NaN в warmup сохраняются —
    downstream сам решает, dropna или маскировать.

    Не сохраняется на диск — пересчитывается в build_dataset.py.

Как добавить альфу:
    Одна строка в FAST_ALPHAS: "f_имя": lambda df: <Series>.
"""


FAST_ALPHAS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    # --- MA deviation ---
    "f_ma_dev_10": lambda df: _sma_deviation(df["close"], 10),
    "f_ma_dev_20": lambda df: _sma_deviation(df["close"], 20),
    "f_ma_dev_50": lambda df: _sma_deviation(df["close"], 50),
    "f_ma_dev_100": lambda df: _sma_deviation(df["close"], 100),
    "f_ma_dev_200": lambda df: _sma_deviation(df["close"], 200),
    # --- RSI ---
    "f_rsi_9": lambda df: ta.rsi(df["close"], length=9),
    "f_rsi_14": lambda df: ta.rsi(df["close"], length=14),
    "f_rsi_21": lambda df: ta.rsi(df["close"], length=21),
    # --- NATR ---
    # "f_natr_14": lambda df: ta.natr(df["high"], df["low"], df["close"], length=14),
    # "f_natr_21": lambda df: ta.natr(df["high"], df["low"], df["close"], length=21),
    # Примеры без периода:
    # "f_macd_hist": lambda df: ta.macd(df["close"], 12, 26, 9).iloc[:, 1],
}


def fast_alpha_columns() -> list[str]:
    """Имена f_*-колонок в порядке, в котором их вернёт compute_fast_alphas."""
    return list(FAST_ALPHAS)


def compute_fast_alphas(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Считает быстрые альфы из OHLCV.

    Вход:  DataFrame с колонками symbol, timestamp, open, high, low, close, volume
    Выход: DataFrame [symbol, timestamp, f_*] — выровнен построчно с ohlcv.

    NaN в warmup сохраняются; downstream сам решает, что с ними делать.
    """
    required = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
    missing = required - set(ohlcv.columns)
    if missing:
        raise KeyError(f"compute_fast_alphas: нет колонок {sorted(missing)}")

    if not ohlcv["timestamp"].is_monotonic_increasing:
        raise ValueError("compute_fast_alphas: timestamp должен быть отсортирован")

    ohlcv = ohlcv.reset_index(drop=True)
    out = ohlcv[["symbol", "timestamp"]].copy()

    for name, build in FAST_ALPHAS.items():
        series = build(ohlcv)
        if series is None:
            raise RuntimeError(f"{name}: функция расчета вернула None")
        out[name] = series

    return out


def _sma_deviation(close: pd.Series, period: int) -> pd.Series:
    ma = ta.sma(close, length=period)
    return (close - ma) / ma.replace(0.0, np.nan)


# def build_dataset(ohlcv: pd.DataFrame):
#     hidden = pd.read_parquet(HIDDEN_PATH)  # [symbol, timestamp, h]
#     stats = pd.read_parquet(STATS_PATH)  # [symbol, timestamp, mean, median, q_*, ...]
#     hurst = pd.read_parquet(HURST_PATH)  # [symbol, timestamp, f_hurst_500]
#     target = pd.read_parquet(TARGET_PATH)  # [symbol, timestamp, fwd_ret_1]
#     fast = compute_fast_alphas(OHLCV)  # пересчёт, 50 мс

#     df = (
#         hidden.merge(stats, on=["symbol", "timestamp"], how="inner")
#         .merge(hurst, on=["symbol", "timestamp"], how="inner")
#         .merge(fast, on=["symbol", "timestamp"], how="inner")
#         .merge(target, on=["symbol", "timestamp"], how="inner")
#         .dropna()
#     )
#     # дальше train/val/test split и нормализация

INPUT_PATH: str = "/mnt/e/TradingViewData/SPX 1D_20_000.csv"
df = load_csv(INPUT_PATH)
df = to_kronos(df)
result = compute_fast_alphas(df)
print(result[19000:19500])
