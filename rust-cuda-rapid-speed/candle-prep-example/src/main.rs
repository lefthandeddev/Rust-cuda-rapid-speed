use polars::prelude::*;
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
};

mod benchmark;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const MINUTE_MS: i64 = 60_000;
const CONTEXT: usize = 512;
const ORIGIN_MS: i64 = 1_704_067_200_000;
const FIELDS: [&str; 6] = ["open", "high", "low", "close", "volume", "amount"];

fn fixture() -> PolarsResult<DataFrame> {
    synthetic_candles(-513..2)
}

fn synthetic_candles(indices: std::ops::Range<i64>) -> PolarsResult<DataFrame> {
    let open_ms: Vec<i64> = indices.clone().map(|i| ORIGIN_MS + i * MINUTE_MS).collect();
    let available_ms: Vec<i64> = open_ms.iter().map(|t| t + MINUTE_MS).collect();
    let mut fields: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::new());
    for step in indices {
        let i = step + 513;
        let base = 100. + (i % 71) as f32 / 16.;
        let open = base + (i % 3) as f32 / 64.;
        let close = base + (i % 5) as f32 / 64.;
        let volume = 400. + (i * 13 % 211) as f32;
        let row = [
            open,
            open.max(close) + 0.125,
            open.min(close) - 0.125,
            close,
            volume,
            close * volume,
        ];
        for (column, value) in fields.iter_mut().zip(row) {
            column.push(value);
        }
    }
    let mut columns: Vec<Column> = vec![
        Series::new("open_ms".into(), open_ms).into(),
        Series::new("available_ms".into(), available_ms).into(),
    ];
    columns.extend(
        FIELDS
            .into_iter()
            .zip(fields)
            .map(|(name, data)| Series::new(name.into(), data).into()),
    );
    DataFrame::new(columns)
}

fn normalize(source: &DataFrame, origin_ms: i64) -> Result<(DataFrame, Value)> {
    if origin_ms.rem_euclid(MINUTE_MS) != 0 {
        return Err("origin must be on the minute grid".into());
    }
    let start = origin_ms
        .checked_sub(CONTEXT as i64 * MINUTE_MS)
        .ok_or("origin underflow")?;
    let open = source.column("open_ms")?.i64()?;
    let available = source.column("available_ms")?.i64()?;
    if open.null_count() != 0 || available.null_count() != 0 {
        return Err("timestamp columns must be present".into());
    }
    let mask = &(&open.gt_eq(start) & &open.lt(origin_ms)) & &available.lt_eq(origin_ms);
    let context = source
        .filter(&mask)?
        .sort(["open_ms"], SortMultipleOptions::default())?;
    if context.height() != CONTEXT {
        return Err(format!(
            "expected {CONTEXT} completed candles, found {}",
            context.height()
        )
        .into());
    }
    let opens = context.column("open_ms")?.i64()?;
    let closes = context.column("available_ms")?.i64()?;
    for (i, (opened, available_at)) in opens
        .into_no_null_iter()
        .zip(closes.into_no_null_iter())
        .enumerate()
    {
        if opened != start + i as i64 * MINUTE_MS || available_at < opened + MINUTE_MS {
            return Err("invalid candle grid, duplicate candle or early availability".into());
        }
    }

    let mut fields = Vec::with_capacity(FIELDS.len());
    for name in FIELDS {
        let data = context.column(name)?.f32()?;
        if data.null_count() != 0 || data.into_no_null_iter().any(|x| !x.is_finite()) {
            return Err(format!("{name} must be nonnull and finite").into());
        }
        fields.push(data.into_no_null_iter().collect::<Vec<_>>());
    }
    for i in 0..CONTEXT {
        let (o, h, l, c, volume, amount) = (
            fields[0][i],
            fields[1][i],
            fields[2][i],
            fields[3][i],
            fields[4][i],
            fields[5][i],
        );
        if l <= 0. || h < o.max(c) || l > o.min(c) || volume < 0. || amount < 0. {
            return Err("invalid OHLCV or amount".into());
        }
    }

    let mut columns = vec![
        context.column("open_ms")?.clone(),
        context.column("available_ms")?.clone(),
    ];
    let mut scaling = serde_json::Map::new();
    for (name, inputs) in FIELDS.into_iter().zip(fields) {
        let mean = inputs.iter().copied().sum::<f32>() / CONTEXT as f32;
        let variance = inputs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / CONTEXT as f32;
        let scale = variance.sqrt() + 1e-5;
        if !mean.is_finite() || !scale.is_finite() {
            return Err(format!("history scaling overflow for {name}").into());
        }
        let values = inputs
            .into_iter()
            .map(|x| (x - mean) / scale)
            .collect::<Vec<_>>();
        columns.push(Series::new(name.into(), values).into());
        scaling.insert(name.into(), json!({"mean":mean,"scale":scale}));
    }
    let receipt = json!({"origin_ms":origin_ms,"history_rows":CONTEXT,
        "source_rows":source.height(),"window_start_ms":start,"fields":scaling,
        "variance":"population","scale_epsilon":1e-5});
    Ok((DataFrame::new(columns)?, receipt))
}

fn write_parquet(path: &Path, mut data: DataFrame) -> Result<()> {
    let file = OpenOptions::new().create_new(true).write(true).open(path)?;
    ParquetWriter::new(&file).finish(&mut data)?;
    file.sync_all()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let [flag, receipt] = args.as_slice()
        && flag == "--benchmark"
    {
        return benchmark::run(Path::new(receipt));
    }
    let [directory] = args.as_slice() else {
        return Err("usage: kronos-candle-prep-example <new-output-directory> | --benchmark <new-receipt.json>".into());
    };
    let output = PathBuf::from(directory);
    fs::create_dir(&output)?;
    let raw = output.join("synthetic-candles.parquet");
    write_parquet(&raw, fixture()?)?;
    let source = ParquetReader::new(File::open(&raw)?).finish()?;
    let (context, mut receipt) = normalize(&source, ORIGIN_MS)?;
    let prepared = output.join("normalized-context.parquet");
    write_parquet(&prepared, context.clone())?;
    let saved = ParquetReader::new(File::open(&prepared)?).finish()?;
    if saved.shape() != context.shape()
        || saved.schema() != context.schema()
        || saved
            .get_columns()
            .iter()
            .zip(context.get_columns())
            .any(|(a, b)| !a.equals_missing(b))
    {
        return Err("prepared Parquet differs from the verified history window".into());
    }
    receipt["parquet_round_trip_exact"] = json!(true);
    let sidecar = File::options()
        .create_new(true)
        .write(true)
        .open(output.join("normalization.json"))?;
    serde_json::to_writer_pretty(&sidecar, &receipt)?;
    sidecar.sync_all()?;
    println!("{}", serde_json::to_string(&receipt)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_only_the_completed_window() -> Result<()> {
        let source = fixture()?;
        let (context, _) = normalize(&source, ORIGIN_MS)?;
        let open = context.column("open_ms")?.i64()?;
        let available = context.column("available_ms")?.i64()?;
        assert_eq!(open.get(0), Some(ORIGIN_MS - CONTEXT as i64 * MINUTE_MS));
        assert_eq!(open.get(CONTEXT - 1), Some(ORIGIN_MS - MINUTE_MS));
        assert_eq!(available.get(CONTEXT - 1), Some(ORIGIN_MS));
        let normalized = context.column("close")?.f32()?;
        assert!(normalized.mean().unwrap().abs() < 2e-4);
        Ok(())
    }

    #[test]
    fn rejects_a_missing_minute_instead_of_using_older_data() -> Result<()> {
        let source = fixture()?;
        let open = source.column("open_ms")?.i64()?;
        let missing = source.filter(&open.not_equal(ORIGIN_MS - MINUTE_MS))?;
        let error = normalize(&missing, ORIGIN_MS).unwrap_err();
        assert!(error.to_string().contains("found 511"));
        Ok(())
    }

    #[test]
    fn excludes_a_candle_before_its_actual_availability() -> Result<()> {
        let mut source = fixture()?;
        let available: Vec<i64> = source
            .column("available_ms")?
            .i64()?
            .into_no_null_iter()
            .map(|ms| if ms == ORIGIN_MS { ms + 1 } else { ms })
            .collect();
        source.replace(
            "available_ms",
            Series::new("available_ms".into(), available),
        )?;
        let error = normalize(&source, ORIGIN_MS).unwrap_err();
        assert!(error.to_string().contains("found 511"));
        Ok(())
    }
}
