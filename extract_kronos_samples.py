"""
extract_kronos_samples.py

Генерирует sample_count траекторий для каждого скользящего окна и сохраняет
срез на последнем шаге прогноза (t + pred_len).

Выход: одна строка на окно — symbol, timestamp (момент t), samples (list<float32>).
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from model import Kronos, KronosPredictor, KronosTokenizer
from tqdm import tqdm

from helpers import load_csv, to_kronos

# ---------------------------------------------------------------------------
# Параметры запуска и семплирования
# ---------------------------------------------------------------------------
INPUT_PATH: str = "/mnt/e/TradingViewData/SPX 1D_20_000.csv"
OUTPUT_DIR: str = "./kronos_samples_spx"

# Архитектурные параметры окна
CONTEXT: int = 512  # Длина исторического окна (seq_len)
PREDICTION_LENGTH: int = 5  # Горизонт прогноза
# (сохраняются значения на t + PREDICTION_LENGTH)

STRIDE: int = 1  # Шаг скользящего окна
FLUSH_EVERY: int = 1024  # Размер буфера перед записью в Parquet

# Параметры семплирования (генерации распределения)
SAMPLE_COUNT: int = 100  # Количество траекторий на окно
TEMPERATURE: float = 1.2  # >1.0 расширяет распределение, делает модель "смелее"
TOP_K: int = 0  # 0 = отключен, сохраняем тяжелые хвосты для risk-анализа
TOP_P: float = 0.95  # Nucleus sampling: отсекает шум, оставляя 95% массы

# Модель и инфраструктура
# MODEL_ID: str = "NeoQuasar/Kronos-base"
MODEL_ID: str = "NeoQuasar/Kronos-mini"
TOKENIZER_ID: str = "NeoQuasar/Kronos-Tokenizer-base"
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

MAX_WINDOWS: int | None = None  # None = все окна; int = ограничить (для отладки)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def extract_forecast_samples(
    predictor: KronosPredictor,
    ohlcv: pd.DataFrame,
    timestamps: pd.Series,
    pred_len: int,
    sample_count: int,
    temperature: float,
    top_k: int,
    top_p: float,
    output_feature_columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Генерирует sample_count траекторий на pred_len шагов вперед
    и возвращает значения на последнем шаге (t + pred_len) для указанных признаков.

    :param predictor: Инициализированный KronosPredictor.
    :param ohlcv: Исторические данные (все 6 признаков для входа модели).
    :param timestamps: Временные метки истории.
    :param pred_len: Горизонт прогноза.
    :param sample_count: Количество траекторий.
    :param temperature: Температура семплирования.
    :param top_k: Top-K фильтрация токенов (0 = отключено).
    :param top_p: Top-P фильтрация токенов.
    :param output_feature_columns: Признаки для сохранения в результат.
    :return: Словарь {feature_name: ndarray[sample_count]} для последнего шага.
    :raises TypeError: Если модель вернула неожиданный тип данных.
    :raises RuntimeError: Если форма выхода не соответствует ожидаемой.
    """
    if output_feature_columns is None:
        output_feature_columns = ["open", "high", "low", "close"]

    bar_step = timestamps.iloc[-1] - timestamps.iloc[-2]
    y_timestamp = pd.Series(
        [timestamps.iloc[-1] + bar_step * (i + 1) for i in range(pred_len)]
    )

    # Накопитель только для целевых признаков
    collected: dict[str, list[float]] = {feat: [] for feat in output_feature_columns}

    for _ in range(sample_count):
        sample_raw = predictor.predict(
            df=ohlcv,  # Модель получает все 6 признаков на вход
            x_timestamp=timestamps,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=temperature,
            top_k=top_k,
            top_p=top_p,
            sample_count=1,
            verbose=False,
        )

        # Приведение к pandas DataFrame
        if isinstance(sample_raw, torch.Tensor):
            # Если тензор, пытаемся определить колонки из модели
            sample_df = pd.DataFrame(sample_raw.detach().cpu().numpy())
        elif isinstance(sample_raw, pd.DataFrame):
            sample_df = sample_raw
        elif isinstance(sample_raw, list):
            sample_df = pd.DataFrame(sample_raw)
        else:
            raise TypeError(
                f"predictor.predict вернул неожиданный тип: {type(sample_raw)}. "
                "Ожидался torch.Tensor, pandas.DataFrame или list."
            )

        # Проверка наличия целевых колонок в выходе
        missing = set(output_feature_columns) - set(sample_df.columns)
        if missing:
            raise RuntimeError(
                f"В выходе predict отсутствуют признаки: {missing}. "
                f"Доступны: {sample_df.columns.tolist()}"
            )

        # Извлекаем значение на ПОСЛЕДНЕМ шаге прогноза (t + pred_len)
        for feat in output_feature_columns:
            last_value = float(sample_df[feat].iloc[-1])
            collected[feat].append(last_value)

    return {
        feat: np.array(values, dtype=np.float32) for feat, values in collected.items()
    }


def build_schema(sample_count: int, feature_columns: list[str]) -> pa.Schema:
    """Схема Parquet с колонками только для ценовых признаков."""
    fields = [
        ("symbol", pa.string()),
        ("timestamp", pa.timestamp("ns")),
    ]
    for feat in feature_columns:
        fields.append((f"samples_{feat}", pa.list_(pa.float32(), sample_count)))

    return pa.schema(fields)


def init_output(
    parquet_path: Path, sample_count: int, feature_columns: list[str]
) -> tuple[pa.Schema, pq.ParquetWriter]:
    schema = build_schema(sample_count, feature_columns)
    writer = pq.ParquetWriter(str(parquet_path), schema, compression="zstd")
    logger.info(
        "Parquet-схема создана: sample_count=%d, features=%s",
        sample_count,
        feature_columns,
    )
    return schema, writer


def flush_buffer(
    writer: pq.ParquetWriter,
    schema: pa.Schema,
    buffer: list[tuple[str, pd.Timestamp, dict[str, np.ndarray]]],
    sample_count: int,
    feature_columns: list[str],
) -> int:
    """Пишет накопленный буфер в Parquet."""
    symbols = [row[0] for row in buffer]
    timestamps = pd.Series([row[1] for row in buffer], dtype="datetime64[ns]")

    arrays = [
        pa.array(symbols, type=pa.string()),
        pa.array(timestamps, type=pa.timestamp("ns")),
    ]

    for feat in feature_columns:
        matrix = np.stack([row[2][feat] for row in buffer]).astype(np.float32)
        feat_array = pa.FixedSizeListArray.from_arrays(
            pa.array(matrix.ravel(), type=pa.float32()),
            list_size=sample_count,
        )
        arrays.append(feat_array)

    writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
    return len(buffer)


def main() -> None:
    # 1. Загрузка данных
    logger.info("Загрузка %s", INPUT_PATH)
    df = load_csv(INPUT_PATH)
    df = to_kronos(df)

    # Входные данные для модели: все 6 признаков
    input_feature_columns = ["open", "high", "low", "close", "volume", "amount"]
    # Сохраняем в результат: только ценовые компоненты
    output_feature_columns = ["open", "high", "low", "close"]

    ohlcv = df[input_feature_columns]
    timestamps = df["timestamp"]
    symbol = df["symbol"].iloc[0]

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"samples_{symbol}.parquet"
    metadata_path = output_dir / f"metadata_{symbol}.json"

    n_rows = len(df)
    if n_rows < CONTEXT:
        logger.error("Строк %d < context=%d. Завершение.", n_rows, CONTEXT)
        return

    context_start_indices = list(range(0, n_rows - CONTEXT + 1, STRIDE))
    if MAX_WINDOWS is not None:
        context_start_indices = context_start_indices[:MAX_WINDOWS]

    n_forecasts = len(context_start_indices)
    logger.info("Прогнозов: %s", f"{n_forecasts:,}")

    # 2. Инициализация модели
    device = torch.device(DEVICE)
    logger.info("Загрузка tokenizer: %s", TOKENIZER_ID)
    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
    logger.info("Загрузка model: %s", MODEL_ID)
    model = Kronos.from_pretrained(MODEL_ID)

    predictor = KronosPredictor(
        model=model,
        tokenizer=tokenizer,
        device=str(device),
        max_context=CONTEXT,
        clip=5,
    )

    if CONTEXT > predictor.max_context:
        raise ValueError(f"context={CONTEXT} > max_context={predictor.max_context}")

    # 3. Стриминговая генерация и запись
    schema, writer = init_output(parquet_path, SAMPLE_COUNT, output_feature_columns)

    total_rows = 0
    nan_forecasts = 0
    buffer: list[tuple[str, pd.Timestamp, dict[str, np.ndarray]]] = []

    try:
        for context_start in tqdm(context_start_indices, desc="Генерация"):
            context_end = context_start + CONTEXT

            samples_dict = extract_forecast_samples(
                predictor,
                ohlcv.iloc[context_start:context_end],
                timestamps.iloc[context_start:context_end],
                pred_len=PREDICTION_LENGTH,
                sample_count=SAMPLE_COUNT,
                temperature=TEMPERATURE,
                top_k=TOP_K,
                top_p=TOP_P,
                output_feature_columns=output_feature_columns,
            )

            forecast_base_timestamp = timestamps.iloc[context_end - 1]

            # Проверка на NaN во всех ценовых признаках
            has_nan = any(
                not np.isfinite(samples_dict[feat]).all()
                for feat in output_feature_columns
            )
            if has_nan:
                nan_forecasts += 1
                logger.warning(
                    "timestamp=%s содержит NaN/inf в сэмплах.",
                    forecast_base_timestamp,
                )

            buffer.append((symbol, forecast_base_timestamp, samples_dict))

            if len(buffer) >= FLUSH_EVERY:
                total_rows += flush_buffer(
                    writer, schema, buffer, SAMPLE_COUNT, output_feature_columns
                )
                buffer = []

        if buffer:
            total_rows += flush_buffer(
                writer, schema, buffer, SAMPLE_COUNT, output_feature_columns
            )

    finally:
        writer.close()

    # 4. Метаданные
    metadata = {
        "model_id": MODEL_ID,
        "tokenizer_id": TOKENIZER_ID,
        "context": CONTEXT,
        "pred_len": PREDICTION_LENGTH,
        "stride": STRIDE,
        "sample_count": SAMPLE_COUNT,
        "temperature": TEMPERATURE,
        "top_k": TOP_K,
        "top_p": TOP_P,
        "output_strategy": "raw_forecast_samples_ohlc_only",
        "output_features": output_feature_columns,
        "samples_format": "FixedSizeList<float32>",
        "n_forecasts": n_forecasts,
        "n_samples": total_rows,
        "nan_forecasts": nan_forecasts,
        "timestamp_range": [str(timestamps.min()), str(timestamps.max())],
        "created_at": datetime.now().isoformat(),
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2, default=str)

    logger.info("Метаданные сохранены в %s", metadata_path)
    logger.info(
        "Готово: %s прогнозов x %d features x %d samples = %s значений.",
        f"{total_rows:,}",
        len(output_feature_columns),
        SAMPLE_COUNT,
        f"{total_rows * len(output_feature_columns) * SAMPLE_COUNT:,}",
    )


if __name__ == "__main__":
    main()
