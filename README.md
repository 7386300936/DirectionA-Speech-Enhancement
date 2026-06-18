
# Direction A: Dynamic Cyclic Weighting for Speech Enhancement



This repository contains the final project implementation for EEB588 Natural Language Processing & Deep Learning.



## Project Overview



This project focuses on speech enhancement / speech separation. The baseline model was modified using Direction A, which adds an input-adaptive cyclic weighting mechanism.



## Method



Direction A uses the following flow:



Pooling → FC → Sigmoid → Scaling



The model generates 4 input-adaptive scaling factors and applies them to the original cyclic weights.



## Dataset Setup



A 40% subset of the dataset was used.



| Item | Count |

|---|---:|

| Training files | 6912 |

| Validation files | 1152 |

| Test files | 1152 |



## Training Setup



| Item | Setting |

|---|---|

| Batch size | 2 |

| Loss function | Negative SI-SNR |

| GPU | NVIDIA RTX 3090 |

| Training type | Fresh training |



## Final Results



The final selected model is the 50-epoch best checkpoint from Epoch 32.



| Metric | Result |

|---|---:|

| SI-SNRi | 14.2525 dB |

| PESQ improvement | 1.0550 |

| STOI improvement | 0.1914 |

| Inference time | 0.1293 sec/file |



## Important Files



- `code/model_SC_CHM_Fusion.py` — main Direction A model modification

- `code/trainnew_blue.py` — training script

- `evaluation/` — evaluation scripts

- `results/` — result files and loss curves

- `presentation/` — final presentation PDF



## Note



Dataset files and checkpoint files are not uploaded to GitHub because they are large.

