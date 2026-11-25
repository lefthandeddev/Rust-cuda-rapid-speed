# A separate contribution for data preparation

This kit includes a bounded example that accepts clean, regularly spaced one-minute candles and prepares one history window. It uses generated prices, documented columns and a local Parquet round trip. No file from a real trading dataset is needed to run it.

For a provider-neutral PR, keep the reusable part small:

1. Read selected columns from Parquet. Accept one symbol and a clearly declared bar period per series. Preserve the original timestamp and availability metadata.
2. Validate schema, time order, duplicates, gaps and price/volume fields. A bar can enter a forecast only once it is closed and available.
3. Compute each forecast window's normalization from that window alone. Store the scaling parameters so forecasts can be converted back to price and volume.
4. Report rejected windows and the reason. Compare rows per second, memory and output values against the current preparation path before calling the change faster.

For **stocks**, a weekend, holiday, early close or halt is different from a missing quote during a session. An equity adapter should declare its exchange calendar and adjustment policy. Keep open, high, low and close on the same adjustment basis. Record whether turnover is provider-reported, estimated or unavailable. A generic layer should leave provider access, corporate-action treatment and market-specific calendars as explicit adapter decisions.

Suggested public split:

- **Inference submission:** publish the input contract, smoke example and full-window inference change. Keep the benchmark focused on forecasting runtime.
- **Data-prep submission:** benchmark a schema-first Polars/Parquet pipeline separately. Test it with public or synthetic crypto and equity-session fixtures. The [CPU benchmark](candle-prep-example/README.md#timing-repeated-windows) establishes agreement and compares two in-memory implementations of the example contract. For training, target one upstream loader and compare its actual time features, normalization, clipping, split boundaries and shifted targets before proposing a drop-in replacement.
