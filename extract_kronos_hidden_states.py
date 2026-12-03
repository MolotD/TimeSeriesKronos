"""
extract_kronos_hidden_states.py

Извлекает только последний hidden state h_T (позиция context-1)
через KronosPredictor.predict(pred_len=1) + forward-hook.

Выход: одна строка на окно — symbol, timestamp, h (list<float32>).

Запуск: python extract_kronos_hidden_states.py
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
# Параметры запуска — правьте перед запуском
# ---------------------------------------------------------------------------
INPUT_PATH: str = "/mnt/e/TradingViewData/SPX 1D_20_000.csv"
OUTPUT_DIR: str = "./kronos_hidden_spx"

CONTEXT: int = 512  # длина окна (seq_len), подаваемая в Kronos
STRIDE: int = 1  # шаг скользящего окна
FLUSH_EVERY: int = 1024  # сколько окон накапливать перед записью в Parquet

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


# ---------------------------------------------------------------------------
# Извлечение h_T через KronosPredictor
# ---------------------------------------------------------------------------
class LastHiddenStateExtractor:
    """
    Перехватывает выход последнего TransformerBlock Kronos и возвращает
    только последнюю позицию по оси seq_len — h_T последнего бара окна.

    Случайности нет: pred_len=1, sample_count=1, model.eval().
    Hook срабатывает на forward-проходе исторической части, до сэмплинга.
    """

    def __init__(self, predictor: KronosPredictor) -> None:
        self.predictor = predictor
        self._hidden_states: torch.Tensor | None = None

        model = predictor.model
        if not hasattr(model, "transformer") or not isinstance(
            model.transformer, torch.nn.ModuleList
        ):
            raise RuntimeError(
                "Не найден model.transformer (nn.ModuleList). "
                "Проверьте структуру через model.named_modules()."
            )

        self._hook_handle = model.transformer[-1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        # [1, context, d_model] → [1, d_model]
        self._hidden_states = tensor[:, -1, :].detach()

    def extract(
        self,
        ohlcv: pd.DataFrame,  # [context, 6]
        timestamps: pd.Series,  # [context]
    ) -> np.ndarray:
        """Возвращает h_T формы [d_model]."""
        self._hidden_states = None

        bar_step = timestamps.iloc[-1] - timestamps.iloc[-2]
        y_timestamp = pd.Series([timestamps.iloc[-1] + bar_step])

        _ = self.predictor.predict(
            df=ohlcv,
            x_timestamp=timestamps,
            y_timestamp=y_timestamp,
            pred_len=1,
            T=1.0,
            top_k=0,
            top_p=1.0,
            sample_count=1,
            verbose=False,
        )

        if self._hidden_states is None:
            raise RuntimeError(
                "Forward hook не был вызван — KronosPredictor не прошёл "
                "через TransformerBlock. Проверьте версию kronos."
            )

        return self._hidden_states.float().cpu().numpy().reshape(-1)  # [d_model]

    def close(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None


# ---------------------------------------------------------------------------
# Parquet: symbol, timestamp, h (list<float32, d_model>)
# ---------------------------------------------------------------------------
def build_schema(d_model: int) -> pa.Schema:
    return pa.schema(
        [
            ("symbol", pa.string()),
            ("timestamp", pa.timestamp("ns")),
            ("h", pa.list_(pa.float32(), d_model)),
        ]
    )


def init_output(
    parquet_path: Path,
    hidden: np.ndarray,
) -> tuple[int, pa.Schema, pq.ParquetWriter]:
    """Создаёт схему и writer по первому h_T. Возвращает non-optional значения."""
    d_model = int(hidden.shape[0])
    schema = build_schema(d_model)
    writer = pq.ParquetWriter(str(parquet_path), schema, compression="zstd")
    logger.info("d_model=%d, Parquet-схема создана.", d_model)
    return d_model, schema, writer


def flush_buffer(
    writer: pq.ParquetWriter,
    schema: pa.Schema,
    buffer: list[tuple[str, pd.Timestamp, np.ndarray]],
    d_model: int,
) -> int:
    """
    Пишет накопленный буфер в Parquet.

    buffer : [(symbol, timestamp, h [d_model]), ...]
    Возвращает число записанных строк (= числу окон).
    """
    symbols = [symbol for symbol, _, _ in buffer]
    timestamps = pd.Series(
        [timestamp for _, timestamp, _ in buffer],
        dtype="datetime64[ns]",
    )

    hidden_matrix = np.stack([h for _, _, h in buffer]).astype(np.float32)
    h_array = pa.FixedSizeListArray.from_arrays(
        pa.array(hidden_matrix.ravel(), type=pa.float32()),
        list_size=d_model,
    )

    arrays = [
        pa.array(symbols, type=pa.string()),
        pa.array(timestamps, type=pa.timestamp("ns")),
        h_array,
    ]
    writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
    return len(buffer)


def validate_parquet(parquet_path: Path, n_windows: int) -> None:
    table = pq.read_table(str(parquet_path), columns=["timestamp"])
    timestamps = table.column("timestamp").to_numpy()

    if len(timestamps) != n_windows:
        raise AssertionError(f"Ожидалось {n_windows} строк, получено {len(timestamps)}")
    if len(np.unique(timestamps)) != n_windows:
        raise AssertionError(
            "timestamp не уникальны — в одном окне больше одной строки."
        )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    # -------------------------------------------------------------------
    # 1. Данные
    # -------------------------------------------------------------------
    logger.info("Загрузка %s", INPUT_PATH)
    df = load_csv(INPUT_PATH)
    df = to_kronos(df)

    feature_columns = ["open", "high", "low", "close", "volume", "amount"]
    ohlcv = df[feature_columns]
    timestamps = df["timestamp"]
    symbol = df["symbol"].iloc[0]

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / f"hidden_states_{symbol}.parquet"
    metadata_path = output_dir / f"metadata_{symbol}.json"

    n_rows = len(df)
    if n_rows < CONTEXT:
        logger.error("Строк %d < context=%d. Завершение.", n_rows, CONTEXT)
        return

    window_starts = list(range(0, n_rows - CONTEXT + 1, STRIDE))
    if MAX_WINDOWS is not None:
        window_starts = window_starts[:MAX_WINDOWS]

    n_windows = len(window_starts)
    logger.info("Окон: %s", f"{n_windows:,}")

    # -------------------------------------------------------------------
    # 2. Модель и предиктор
    # -------------------------------------------------------------------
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

    # -------------------------------------------------------------------
    # 3. Извлечение h_T со стриминговой записью
    # -------------------------------------------------------------------
    extractor = LastHiddenStateExtractor(predictor)

    writer: pq.ParquetWriter | None = None
    schema: pa.Schema | None = None
    d_model: int = 0  # 0 = «ещё не инициализировано»
    total_rows = 0
    nan_windows = 0
    buffer: list[tuple[str, pd.Timestamp, np.ndarray]] = []

    try:
        for start in tqdm(window_starts, desc="Окна"):
            end = start + CONTEXT

            h = extractor.extract(
                ohlcv.iloc[start:end],
                timestamps.iloc[start:end],
            )

            if writer is None:
                d_model, schema, writer = init_output(parquet_path, h)

            assert schema is not None
            assert writer is not None

            last_timestamp = timestamps.iloc[end - 1]

            if not np.isfinite(h).all():
                nan_windows += 1
                logger.warning("timestamp=%s содержит NaN/inf.", last_timestamp)

            buffer.append((symbol, last_timestamp, h))
            if len(buffer) >= FLUSH_EVERY:
                total_rows += flush_buffer(writer, schema, buffer, d_model)
                buffer = []

        if buffer:
            assert writer is not None
            assert schema is not None
            total_rows += flush_buffer(writer, schema, buffer, d_model)
    finally:
        extractor.close()
        if writer is not None:
            writer.close()

    if d_model == 0:
        logger.error("Не удалось получить hidden states. Завершение.")
        return

    # -------------------------------------------------------------------
    # 4. Метаданные
    # -------------------------------------------------------------------
    metadata = {
        "model_id": MODEL_ID,
        "tokenizer_id": TOKENIZER_ID,
        "context": CONTEXT,
        "stride": STRIDE,
        "max_context": predictor.max_context,
        "output_strategy": "last_hidden_state_only",
        "hidden_column_format": "list<float32>",
        "d_model": int(d_model),
        "n_windows": n_windows,
        "n_samples": total_rows,
        "timestamp_range": [
            str(timestamps.min()),
            str(timestamps.max()),
        ],
        "feature_columns": feature_columns,
        "nan_windows": nan_windows,
        "created_at": datetime.now().isoformat(),
    }
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2, default=str)
    logger.info("Метаданные сохранены в %s", metadata_path)

    # -------------------------------------------------------------------
    # 5. Валидация
    # -------------------------------------------------------------------
    logger.info("Валидация Parquet…")
    validate_parquet(parquet_path, n_windows)

    logger.info(
        "Готово: %s окон × %d (d_model) = %s значений, d_model=%d",
        f"{n_windows:,}",
        d_model,
        f"{total_rows * d_model:,}",
        d_model,
    )


if __name__ == "__main__":
    main()
