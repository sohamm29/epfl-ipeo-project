# Training Compute & Carbon Cost Log

Automatically updated at the end of `src/report.ipynb`.

| Timestamp | Model | Epochs | Hardware | Duration (s) | Energy (kWh) | CO2eq (kg) |
| --- | --- | --- | --- | --- | --- | --- |
| N/A | unet-base | N/A | 1 x Tesla V100-SXM2-32GB | N/A | N/A | N/A |
| 2026-12-29 10:12:00 | unet-base | 20 | 1 x Tesla V100-SXM2-32GB | 6103.5 | 0.4132 | 0.0153 |
| 2026-12-29 21:49:00 | unet-base | 20 | 1 x Tesla V100-SXM2-32GB | 6241.5 | 0.4326 | 0.0170 |
| 2026-12-30 02:49:00 | unet-base | 40 | 1 x Tesla V100-SXM2-32GB | 12351.2 | 0.7345 | 0.0256 |
| 2026-12-30 16:17:09 | unet-base | 50 | 1 x Tesla V100-SXM2-32GB | 11935.7 | 1.5982 | 0.0627 |
| 2026-12-31 15:53:14 | unet-finetune-lr0.001 | 40 | 1 x Tesla V100-SXM2-32GB | 177.5 | 0.0140 | 0.0005 |
| 2026-12-31 15:56:21 | unet-finetune-lr0.0001 | 40 | 1 x Tesla V100-SXM2-32GB | 176.9 | 0.0149 | 0.0006 |
| 2026-12-31 15:59:25 | unet-finetune-lr1e-05 | 40 | 1 x Tesla V100-SXM2-32GB | 175.1 | 0.0128 | 0.0005 |
| 2026-12-31 16:13:08 | unet-finetune-final | 36 | 1 x Tesla V100-SXM2-32GB | 277.6 | 0.0305 | 0.0012 |
| 2027-01-01 18:55:07 | unet-finetune-v2 (lr 0.001, all layers) | 150 | 1 x Tesla V100-SXM2-32GB | 658.8 | 0.0515 | 0.0020 |
| 2027-01-01 19:06:04 | unet-finetune-v2 (lr 0.0003, all layers) | 150 | 1 x Tesla V100-SXM2-32GB | 656.9 | 0.0508 | 0.0020 |
| 2027-01-01 19:16:21 | unet-finetune-v2 (lr 0.001, encoder frozen) | 150 | 1 x Tesla V100-SXM2-32GB | 616.8 | 0.0467 | 0.0018 |
| 2027-01-01 19:26:42 | unet-finetune-v2 (lr 0.0003, encoder frozen) | 150 | 1 x Tesla V100-SXM2-32GB | 620.7 | 0.0469 | 0.0018 |
| 2027-01-01 19:43:54 | unet-finetune-v2-final | 150 | 1 x Tesla V100-SXM2-32GB | 809.2 | 0.0651 | 0.0026 |
| **Total (14 run(s))** | — | **1036** | — | **40801.4** | **3.5117** | **0.1336** |
