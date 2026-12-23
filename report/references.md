# References, tools and licences

Only items we have actually read, used or explicitly considered are listed. "Status" says which. Links were taken from the
project's own README/paper or the upstream project pages; **verify DOIs/licence texts before final publication**.

## Datasets
| Ref | What | Licence / terms | Status |
|---|---|---|---|
| [N5K] Thames, Karpur, Norris, Xia, Panait, Weyand, Sim. *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food.* CVPR 2021. arXiv:2103.03375 (v2, 22 Jun 2021). https://arxiv.org/abs/2103.03375 | Paper introducing the dataset (read in full, see `literature/nutrition5k_thames2021.md`). | Paper: arXiv. | Read |
| Nutrition5k dataset. https://github.com/google-research-datasets/Nutrition5k (repo archived by owner; GCS bucket `gs://nutrition5k_dataset`) | ~5k cafeteria dishes; we downloaded only `metadata/`, `dish_ids/` and `imagery/realsense_overhead/` (3,490 overhead RGB-D dishes, 3.18 GB). | **Data: CC BY 4.0** (attribution required: cite [N5K]). The repo's licence covers data only, not code. | Used (audit, optional pre-training) |
| v1 dataset (Ali's own Iranian-food photos with measured volume) | 4 foods x 6 plate types, >3,000 samples | Private, owned by Ali; **never commit** | Pending delivery |

## Models and methods
| Ref | Use | Licence | Status |
|---|---|---|---|
| Howard et al. *Searching for MobileNetV3.* ICCV 2019. arXiv:1905.02244 | Default per-photo backbone (`mobilenetv3_large_100`), chosen for speed. | Paper; timm weights Apache-2.0 | Used |
| Ultralytics **YOLO11** (segmentation `yolo11n-seg/yolo11s-seg`). https://github.com/ultralytics/ultralytics | Stage 1 food + plate segmentation. | **AGPL-3.0** (or paid Enterprise licence). **Deployment implication:** serving a YOLO11-based model over a network can oblige us to publish the *entire* service source under AGPL-3.0 unless an Enterprise licence is bought or the detector is replaced (e.g. by a permissively licensed model or our own segmentation head). Decide before the server phase. This repo is public, which is compatible with AGPL for the training code. | Used (training code); licence decision open |
| Ravi et al. *SAM 2: Segment Anything in Images and Videos.* arXiv:2408.00714 (Meta) | Candidate **training-time** tool to auto-generate / refine masks. | Apache-2.0 (code and checkpoints, per upstream repo) - verify | Considered only |
| Yang et al. *Depth Anything V2.* NeurIPS 2024, arXiv:2406.09414 | EXP-010 used `depth-anything/Depth-Anything-V2-Small-hf`. EXP-014 adds Base (`Depth-Anything-V2-Base-hf`) and Large (`Depth-Anything-V2-Large-hf`) plus a custom Hugging Face id. | Small model Apache-2.0; larger checkpoints CC BY-NC 4.0 - verify per checkpoint | Small used; Base/Large code ready, laptop run pending |
| Liu et al. *A ConvNet for the 2020s* (ConvNeXt). CVPR 2022. Tan and Le. *EfficientNet.* ICML 2019. | EXP-015 candidate Stage 2 backbones (`convnext_tiny`, `efficientnet_b3`) via timm. | Papers; timm weights as published by the checkpoint authors - verify | Code ready, laptop run pending |
| Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193 (Meta) | Candidate frozen/pre-trained feature backbone. | Apache-2.0 (code/weights as released in 2023-24) - verify | Considered only |
| Liquid AI **LFM3-Omni** (`lfm3-omni`) | Considered as a general multimodal model (e.g. for labelling / verification). | **LFM Open License v1.0** (not an OSI licence; has usage thresholds/conditions) - read the licence before any use; not used. | Considered, not used |
| Ilse, Tomczak, Welling. *Attention-based Deep Multiple Instance Learning.* ICML 2018. arXiv:1802.04712 | Gated attention pooling over the K photos in our fusion head. | Paper | Used (method) |

## Libraries
| Library | Version used | Licence | Role |
|---|---|---|---|
| PyTorch (+torchvision) | 2.6.0+cu124 / 0.21.0+cu124 | BSD-3-Clause | Training / inference. cu124 build required for the Pascal GTX 1050 (sm_61). |
| timm (PyTorch Image Models, R. Wightman) | 1.0.31 | Apache-2.0 | Backbones |
| ONNX / ONNX Runtime | 1.23.2 / 1.32.0 | Apache-2.0 / MIT | Export and CPU inference |
| OpenCV (headless) | 5.1.0.95 | Apache-2.0 | Mask geometry, crops |
| NumPy, pandas, scikit-learn | 2.2.6 / 3.1.2 / 1.9.1 | BSD-3-Clause | Data handling, splits |
| albumentations | 2.0.8 | MIT | Augmentation |
| matplotlib, openpyxl | 3.11.2 / 3.1.5 | PSF-based / MIT | Report figures, workbook |
| uv (Astral) | 0.13.7 | MIT / Apache-2.0 | Environment management |

Exact versions of every run are in `experiments/EXP-000_environment/data/environment.csv`.
