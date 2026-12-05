# Final test: CatBoost vs B1+t

Snapshots 2017-05-01 .. 2017-08-17; model, calibrator, H, K and policy frozen by `7447ec4750a67b144d0eac90c158089fd73835b2`.
Generated once by `make final-test`; published whatever the outcome.
Stage 2 criteria passed: **True**.

| Hotel | Lift@20 [95% CI] | Precision@20 model / B1+t | AP model / B1+t | Brier model / B1+t | Mean daily loss rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| City Hotel | 7.23 [5.51; 9.46] | 34.7% / 16.9% | 0.222 / 0.094 | 0.0412 / 0.0450 | 4.8% |
| Resort Hotel | 4.04 [3.53; 4.62] | 17.6% / 14.2% | 0.129 / 0.100 | 0.0410 / 0.0413 | 4.4% |

Tables: [test_gate.csv](test_gate.csv), [test_metrics.csv](test_metrics.csv).
