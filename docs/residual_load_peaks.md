# Winter peak errors in the direct residual load model

The direct LightGBM model reduced peak underprediction in winter 2025–26 when it forecast the change from the six-hour average immediately before issuance. Mean bias on the highest 216 observed hours moved from −2,151 to −1,527 MWh. The improvement is exploratory. The same winter had already been inspected in the earlier calibration study, and the estimated improvement varies substantially by week.

## Diagnosis

The original model overpredicted the 216 hours it ranked highest by 2,003 MWh on average, even as it underestimated the 216 highest observations. The two sets shared 149 hours. Selecting extremes by actual load naturally concentrates negative errors, so a uniform increase would be difficult to justify. The strongest evidence for using a recent reference level came from the earlier winters. A model that learns changes can extrapolate with the observed starting level even when tree predictions of absolute load flatten near the edge of training data. The experiment does not identify a single cause of the errors.

## Design

The comparison uses corrected v3 history, identical winter fit dates, the same LightGBM settings and the existing fixed pooling rule. Each model calibrates its own errors over the same 28 eligible November days. The hourly median and corrected tails use adjacent leads within two hours. Calibration stays fixed through winter. The script reproduces the saved original winter medians, tails and labels to within 0.000001 MWh before writing results.

Alongside the original model, four candidates add recent levels and day-over-day changes for residual load, consumption, wind, solar, temperature, wind speed and radiation. The weather inputs are past observations. All new features use only hours before the midnight UTC origin. They assume those readings were published by issuance. One candidate predicts the level directly. Three predict changes from the previous day's matching hour, the prior 24-hour mean or the prior six-hour mean. The reference level is added back before calibration. No realized peak indicator enters a forecast.

Selection uses winters 2023–24 and 2024–25 only. Each winter contributes equally. Candidates must stay within 2% of the original all-hour weighted interval score (WIS) and non-peak MAE. Among those, the lowest peak MAE plus mean positive shortfall wins. This counts each MWh of underprediction twice and each MWh of overprediction once. The same top 216 actual hours define peaks in each winter, including the leap winter. The six-hour model won this comparison. Its development peak bias changed from +672 to −1,300 MWh in the first winter and from −1,453 to −411 MWh in the second.

## Winter 2025–26 evaluation

| Metric | Original | Six-hour change |
| --- | ---: | ---: |
| Peak bias, forecast minus actual | −2,151 | −1,527 |
| Mean peak shortfall, with overpredictions counted as zero | 2,850 | 2,343 |
| Peak MAE | 3,550 | 3,158 |
| Peak hours underpredicted | 74.5% | 65.3% |
| Peak 80% interval coverage | 83.3% | 84.7% |
| Non-peak MAE | 3,584 | 3,420 |
| All-hour MAE | 3,581 | 3,394 |
| All-hour WIS | 2,272 | 2,182 |
| All-hour 80% interval coverage | 80.7% | 77.8% |
| All-hour interval width | 11,724 | 10,173 |

Energy and scores are in MWh. At the maximum observed hour, January 6 at 08 UTC, actual load was 86,702 MWh. The median rose from 77,734 to 83,779 MWh and the upper bound rose from 84,037 to 88,208 MWh.

The largest remaining issue is the final six lead hours. Their 77 peak observations had mean bias of −2,925 MWh versus −2,892 originally. Leads 7–12 improved from −1,758 to −598. Both methods identified 149 of the top 216 hours. Bias on the new model's own highest forecasts increased to +2,774 MWh. These results support testing the new point forecast further while retaining the existing benchmark.

The 216 peak observations span only 30 days, including 170 hours in January. Resampling paired seven-day circular blocks 5,000 times with peak membership fixed gave a 95% interval of −761 to +1,688 MWh for the signed bias change and −959 to +564 MWh for the MAE change. Both include zero. Confirm the result on another winter before changing operational forecasts.

## Reproduction

Run `python -m src.benchmarks.residual_peaks` from the repository root with the v3 cache and existing winter predictions available. Run `python -m pytest -q tests/test_residual_peaks.py` for focused checks. Only `reports/residual_load_peaks/` receives outputs. The directory contains hourly predictions, grouped scores, lead diagnostics and a manifest with the selection, fit dates and uncertainty estimates. No models are persisted.
