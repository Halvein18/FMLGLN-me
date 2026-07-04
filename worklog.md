# FMLGLN 复现 worklog

论文：FMLGLN: Fast Multi-layer Graph Linear Network（SGC/SIGN 路线，预处理式图节点分类）
目标：复现论文 Table VI 的 Micro-F1，优先小数据集跑通。

---

## 环境

| 项 | 值 |
|----|----|
| conda 环境 | `fmlgln`（Python 3.11.15，conda-forge 频道创建） |
| GPU | RTX 5090 D v2，算力 sm_120 (12,0) |
| PyTorch | **2.11.0+cu128**（论文要求的 ≥1.6 老版在 5090 上跑不了，已换新版，实测 CUDA matmul 通过） |
| 其他 | numpy 2.4.6 / scipy 1.17.1 / scikit-learn 1.9.0 / networkx 3.6.1 / pandas 3.0.3 / matplotlib 3.11.0 |
| 未装 | `torch_geometric` / `torch_sparse` / `ogb`（仅 papers100M 变体需要，留到那步再装） |

创建过程两个坑：
1. conda 清华镜像的 `nvidia`/`pytorch` 频道 404 → 用 `conda create ... -c conda-forge --override-channels`。
2. 清华 pip 镜像下载中断/卡死 → 改用阿里云镜像 `mirrors.aliyun.com/pypi/simple`。

---

## 数据

- 格式：GraphSAINT 标准，每个数据集 5 文件 `adj_full.npz / adj_train.npz / feats.npy / class_map.json / role.json`。
- 代码期望路径：`../../DataSet/<dataset>`（相对各子目录）→ 即 `/home/ps/Desktop/DataSet/<dataset>`。
- 落盘位置：`/DATA/FMLGLN/DataSet/`，再软链 `/home/ps/Desktop/DataSet -> /DATA/FMLGLN/DataSet`。
- 下载源与坑：
  - GraphSAINT 原始数据在 Google Drive 文件夹 `1zycmmDES39zVlbVCYs88JTJ1Wm5FbfLz`。用 `gdown.download_folder(skip_download=True)` 拿到全部文件 ID（见下）。
  - **Drive 配额坑**：热门文件报 "Too many users have viewed or downloaded this file recently"（文件级全局配额，约 24h 重置），部分小文件报 "Cannot retrieve the public link"（节流）。gdown 逐文件下不稳定。
  - **DGL CDN 镜像**（直连无配额）：`https://data.dgl.ai/dataset/{flickr,reddit,yelp,ppi}.zip`。
    - `flickr.zip` = GraphSAINT 格式的 4 文件（缺 `adj_train.npz`）。✅ 用它拿到 flickr。
    - `ppi.zip` = DGL 归纳式 PPI 格式（train/valid/test 分图），**与 FMLGLN 需要的 GraphSAINT 5-npz 不同，不能用**。

| 数据集 | 状态 | 缺失文件 | 节点 | 边 | 论文 Micro-F1 |
|--------|------|---------|-----:|----:|:----:|
| PPI    | ⚠️ 2/5 | feats.npy / class_map.json / role.json（Drive 配额锁） | 14,755 | 225,270 | 0.970 |
| Flickr | ✅ 4/5 可用 | adj_train.npz（FMLGLN_Trn 不用，可忽略/补 patch） | 89,250 | 899,756 | 0.509 |
| 其余（reddit/yelp/amazon/ogbn-*）| 未下 | | | | |

PPI 待补文件的 Drive ID：feats `1-2Y06R0Ps0Jl2C9GpgmWfmarCXU6B0e0` / role `1zipPm-NDR4nEb14JMki9PNrWGziMndlx` / class_map `1RFxSE5ZqwFc9LTZQZqjI0wQ3Kf4vN84x`。
可选补法：等 ~24h 配额重置后重试 gdown；或重新授权 Google Drive MCP，用"服务器端拷贝"绕过配额。

---

## 关键发现 / 坑

1. **`np.int` 已删除**：`*/utils.py` 的 `load_data()` 用了 `.astype(np.int)`（如 `FMLGLN_Trn/utils.py:87-88`），numpy 2.x 已移除 `np.int` 别名，跑时会 `AttributeError`。→ 真跑前改成 `np.int64` 或 `int`。
2. **学习率 schedule 论文 vs 代码不一致**：论文正文写 140/160/180 epoch 各 ×0.1，但 `model.py:108 adjust_learning_rate` 实际是 100/140/180。复现以代码为准。
3. **`FMLGLN_Trn` 不用 adj_train**：`main.py:70` 自己用 `adj_full[idx_trn][:,idx_trn]` 构训练邻接矩阵，返回的 `adj_train` 未使用；但 `load_data` 仍强制加载 `adj_train.npz`，所以文件仍需下载（或改 load_data）。
4. 论文报告的 5 个小数据集结果与作者仓库自带 log 中 `result.txt` 完全一致（PPI 0.970 / Flickr 0.511 / Reddit 0.953 / Yelp 0.642 / Amazon 0.791）。

---

## 代码改动清单

（暂无，仅新增 `.gitignore`、`worklog.md`，未改源码）

---

## 训练记录

（暂无，按用户要求暂不跑实验）

---

## 待办 / 下一步

1. [x] 软链 `/home/ps/Desktop/DataSet -> /DATA/FMLGLN/DataSet` 已建。
2. [ ] **补齐 PPI 的 3 个文件**（Drive 配额锁）：等 ~24h 重试 / 重新授权 Drive 走拷贝绕过。
3. [ ] 改 `utils.py` 的 `np.int` → `np.int64`（跑前必做）。
4. [ ] flickr 若跑 FMLGLN_Trn，需处理缺失的 adj_train.npz（patch load_data 使其可选，因 Trn 不用它）。
5. [ ] 先跑 `FMLGLN_Trn` Flickr（对标 0.509）；PPI 补齐后对标 0.970。
6. [ ] 通过后再铺开 reddit/yelp/amazon；最后处理 papers100M（需装 PyG/ogb）。
