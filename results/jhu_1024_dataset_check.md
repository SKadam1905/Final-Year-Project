# jhu_1024: density maps against head counts

| split | images | heads | density_sum | worst_error_pct | worst_image | maps_over_1pct | longest_side_px | mean_size |
|---|---|---|---|---|---|---|---|---|
| train | 2272 | 844642 | 844642.0 | 1.1e-06 | train_1002 | 0 | 1024 | 876x555 |
| val | 500 | 148504 | 148504.0 | 9.6e-07 | val_4282 | 0 | 1024 | 865x555 |
| test | 1600 | 521859 | 521859.0 | 7.7e-07 | test_0749 | 0 | 1024 | 868x551 |

- Longest side 1024 px and both sides multiples of 8, with the head points scaled the same way, so every density map still sums to its annotated count. Official splits kept. The raw download's checks are in `results/jhu_dataset_check.md`.
