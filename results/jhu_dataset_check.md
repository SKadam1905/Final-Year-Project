# JHU-CROWD++: density maps against head counts

| split | images | heads | density_sum | worst_error_pct | worst_image | maps_over_1pct | longest_side_px | mean_size |
|---|---|---|---|---|---|---|---|---|
| train | 2272 | 844642 | 844642.0 | 1.1e-06 | train_1002 | 0 | 2048 | 1177x746 |
| val | 500 | 148504 | 148504.0 | 9.6e-07 | val_4282 | 0 | 2048 | 1135x723 |
| test | 1600 | 521859 | 521859.0 | 7.8e-07 | test_1661 | 0 | 2048 | 1147x730 |

- Long side limited to 2048 px (JHU's own limit) and both sides made multiples of 8, with the head points scaled the same way. Geometry-adaptive kernels, as for ShanghaiTech Part A, so the targets match what the published weights were trained on. Official train/val/test splits are kept.
- Raw download: train 2272 images, 844,642 heads, 0 count mismatches, 2 with no heads, 63 distractors, 255 heads outside the image, stray files: -; val 500 images, 148,504 heads, 0 count mismatches, 0 with no heads, 12 distractors, 74 heads outside the image, stray files: val.txt; test 1600 images, 521,859 heads, 0 count mismatches, 4 with no heads, 31 distractors, 161 heads outside the image, stray files: -.
- 490 of 1,515,005 annotated heads (0.032%) lie outside their image. They keep their place in the count (the official counts include them) and are moved to the nearest edge in the density map.
- 7 images have a head more than 50 px outside: annotation errors in the dataset, left as published. Validation and test scores compare counts only, so these do not affect them:
- val/4282 (800x534): 50 of 101 heads outside, furthest 944 px
- train/0276 (1328x2000): 148 of 2409 heads outside, furthest 399 px
- test/3589 (800x531): 42 of 1012 heads outside, furthest 338 px
- train/3012 (3697x2556): 2 of 105 heads outside, furthest 65 px
- train/1392 (5616x3744): 3 of 489 heads outside, furthest 110 px
- test/1049 (1999x1311): 15 of 2552 heads outside, furthest 476 px
- test/2070 (2501x1563): 28 of 6073 heads outside, furthest 181 px
- Checked by eye (`results/qa/jhu_density_examples.png`, git-ignored): the density sits on the heads in the sparse, median, dense and largest samples, and a no-heads image (snowmen) has an empty map. val/4282 is visibly wrong: half its heads are piled in the bottom-right corner, which suggests it was labelled at a larger scale. train/0057 has a sharp-edged rectangle of higher density in its far crowd, which looks like uneven annotation.
