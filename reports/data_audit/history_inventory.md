# Historical Market Data Inventory Report

- **Generated (UTC):** 2026-12-09 05:47:43 UTC
- **Data Source:** `exness_mt5_demo` (`Exness-MT5Trial15`, DEMO)
- **MT5 Terminal Setting:** `Max bars in chart = Unlimited` (confirmed by user)

## Summary Table

| Canonical | MT5 Symbol | M1 Earliest (UTC) | M1 Latest (UTC) | Total M1 Bars | Tick Earliest (UTC) | Tick Latest (UTC) | Total Ticks | Errors |
|---|---|---|---|---:|---|---|---:|---|
| `XAUUSD` | `XAUUSDr` | `2014-01-14T00:00:00` | `2026-12-09T05:47:00` | 3,390,162 | `2026-01-13T00:00:00` | `2026-12-09T05:47:42` | 58,130,617 | None |
| `SPX500` | `US500r` | `2025-06-22T22:00:00` | `2026-12-09T05:47:00` | 519,371 | `2026-01-13T00:00:00` | `2026-12-09T05:47:42` | 37,558,672 | None |
| `NAS100` | `USTECr` | `2025-06-22T22:00:00` | `2026-12-09T05:47:00` | 519,928 | `2026-01-13T00:00:00` | `2026-12-09T05:47:42` | 133,472,055 | None |
| `USOIL` | `USOILr` | `2017-01-03T02:02:00` | `2026-12-09T05:47:00` | 3,456,547 | `2026-01-13T00:00:00` | `2026-12-09T05:47:41` | 33,224,445 | None |
| `EURUSD` | `EURUSDr` | `2007-01-01T22:00:00` | `2026-12-09T05:47:00` | 7,271,326 | `2026-01-13T00:00:00` | `2026-12-09T05:47:41` | 8,130,180 | None |
| `GBPUSD` | `GBPUSDr` | `2008-01-02T07:01:00` | `2026-12-09T05:47:00` | 6,949,809 | `2026-01-13T00:00:00` | `2026-12-09T05:47:41` | 11,313,885 | None |

## Notes on MT5 Historical Availability

- Only data actually served by the Exness MT5 Demo server is reported; no multi-decade history is assumed.
- Periods where tick history is unavailable while M1 bars exist will be tagged `BAR_ONLY` in the Data Audit Gate.
