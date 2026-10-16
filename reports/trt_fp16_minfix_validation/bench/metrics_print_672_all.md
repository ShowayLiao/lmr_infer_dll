# 图像级指标（all split）

`auroc/aupr/f1max/pb5` 的 `_fp32` 列是参考引擎自己的指标；
换引擎的真实代价要读 `*_delta` 与 `label_flips`，而不是把 fp16 的数字与 0.5 比。

| cmp_id | n_normal | n_anomalous | auroc_fp32 | auroc_cmp | aupr_fp32 | aupr_cmp | f1max_fp32 | f1max_cmp | pb5_fp32 | pb5_cmp | label_flips | near_threshold_samples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| limr_print_672.fp16_full_default | 20 | 39 | 1.0000 | 0.5000 | 1.0000 | 0.6610 | 1.0000 | 0.7959 | 1.0000 | 0.0000 | 21 | 59 |
| limr_print_672.fp16_minfix_default | 20 | 39 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

口径复核（sklearn vs torchmetrics，用 fp32 参考引擎的分数）：
- 本脚本 sklearn: auroc=1.000000 aupr=1.000000 f1max=1.000000
- torchmetrics   : auroc=1.0 aupr=1.0 f1max=1.0
