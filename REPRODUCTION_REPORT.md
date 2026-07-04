# FMLGLN 复现报告

论文：*FMLGLN: Fast Multi-layer Graph Linear Network*（Zhu et al.）
复现范围：`FMLGLN_Trn`（归纳式训练）在两个最小数据集 **PPI**、**Flickr** 上的节点分类。
更新日期：2026-07-04

---

## 一、结论

两个数据集均复现达标，测试 Micro-F1 与论文 Table VI 及作者仓库自带结果在千分位内一致。

| 数据集 | 任务 | **本次复现** | 论文 (Table VI) | 作者仓库 result.txt | 与论文差 | 结论 |
|--------|------|:----:|:----:|:----:|:----:|:----:|
| **PPI** | 多标签 · 121 类 | **0.9710** | 0.970 | 0.97038 | +0.001 | ✅ 达标 |
| **Flickr** | 单标签 · 7 类 | **0.5076** | 0.509 | 0.51051 | −0.001 | ✅ 达标 |

原始精确数值见 [`results/reproduction_metrics.csv`](results/reproduction_metrics.csv)。

---

## 二、复现环境

| 项 | 值 |
|----|----|
| GPU | NVIDIA RTX 5090 D v2（算力 sm_120） |
| PyTorch | 2.11.0+cu128 |
| Python / 关键库 | 3.11 · numpy 2.4.6 · scipy 1.17.1 · scikit-learn 1.9.0 · networkx 3.6.1 |
| conda 环境 | `fmlgln` |

> 论文/README 要求的 PyTorch ≥1.6 在 RTX 5090 上无法运行（缺 sm_120 kernel），故改用适配的 cu128 新版。

---

## 三、超参（与论文 Table IV「Best parameters」一致）

| 数据集 | BatchNorm | lr | weight_decay | epochs | batch_size | seed | 优化器 |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| PPI | True | 0.01 | 1e-4 | 200 | 128 | 123 | Adam |
| Flickr | False | 0.1 | 0.01 | 200 | 128 | 123 | Adam |

学习率 schedule（`model.py`）：前 5 epoch 线性 warmup，之后在 100/140/180 epoch 各 ×0.1。
（注：论文正文写 140/160/180，与代码不符，复现以代码为准。）

---

## 四、为运行所做的代码修复

作者代码写于 2021 年，需修复库版本兼容与单标签分支的两个 bug。**均不改动算法逻辑**，多标签路径（PPI）不受后两项影响。

| # | 文件 | 修改 | 原因 |
|---|------|------|------|
| 1 | `utils.py` | `np.int` → `np.int64` | numpy 2.x 删除 `np.int` 别名 |
| 2 | `dataset.py` | 删除 `import torchvision` | 未使用的残留导入 |
| 3 | `model.py` | `micro_score.item()` → `float(...)` | sklearn 1.9 的 `f1_score` 返回 Python float |
| 4 | `main.py` | `np.array2string(...)` → `str(...)` | `test_accuracy` 为 float，array2string 需数组 |
| 5 | `main.py` | 4 个 `type=bool` → `type=str2bool` | argparse `type=bool` 有 bug（`bool("False")==True`），无法命令行设 BatchNorm=False |
| 6 | `model.py` | 单标签 `CrossEntropyLoss(reduction='none')` → 默认 mean | reduction='none' 返回向量，`loss.backward()` 需标量 |

---

## 五、复现步骤

```bash
conda activate fmlgln
cd FMLGLN_Trn

# PPI（多标签，用默认参数即最佳配置）
python main.py

# Flickr（单标签）
python main.py --dataset flickr --single_class True --BatchNorm False --lr 0.1 --weight_decay 0.01
```

数据位于 `../../DataSet/<dataset>/`（GraphSAINT 5-npz 格式，实际软链到 `/DATA/FMLGLN/DataSet`）。
每次运行在 `FMLGLN_Trn/log/<dataset>_<时间戳>/` 产出 `result.txt` / `log.txt` / `hyperparams.json` / `model.pkl`。

---

## 六、结果工件

| 数据集 | 结果目录 |
|--------|----------|
| PPI | `FMLGLN_Trn/log/ppi_2026-07-04_17-11-11/` |
| Flickr | `FMLGLN_Trn/log/flickr_2026-07-04_17-34-39/` |

---

## 七、待复现（后续）

Reddit、Yelp、Amazon、ogbn-products、ogbn-papers100M。其中 Yelp/Amazon/papers100M 数据较大，papers100M 另需安装 PyG / ogb。
