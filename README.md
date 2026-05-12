# GNN Node Classification

A comparative study of three Graph Neural Network architectures — **GraphSAGE**, **GCN**, and **GAT** — applied to node classification across five datasets: three 2D geometric datasets and two academic citation networks.

---

## Project Description

This project benchmarks three GNN models on node classification tasks across two experimental settings. In Task 1, 2D point-cloud datasets are converted into graphs using k-Nearest Neighbour (k=5) edge construction, then classified using graph-based learning. In Task 2, the same models are evaluated on real-world academic citation graphs from the Planetoid benchmark suite.

Each model is trained with a 70/30 stratified train/test split over 200 epochs using the Adam optimizer. Performance is measured using accuracy and weighted F1-score, and results are visualized through decision boundary plots, loss curves, and comparison tables. A cross-assignment comparison against Assignments 1 (k-NN/SVM) and 2 (MLP) is also included to track progress in model expressiveness.

---

## Models

| Model | Architecture | Reference |
|---|---|---|
| GraphSAGE (Baseline) | SAGEConv × 2 + Dropout | [Hamilton et al., 2017](https://arxiv.org/abs/1706.02216) |
| GCN | GCNConv × 2 + Dropout | [Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907) |
| GAT | GATConv × 2 (8 heads) + Dropout | [Veličković et al., 2018](https://arxiv.org/abs/1710.10903) |

---

## Datasets

### Task 1 — 2D Geometric Datasets

| Dataset | Description |
|---|---|
| `moons1` | Two interleaving half-moon shapes |
| `spiral1` | Spiral pattern |
| `halfkernel` | Half-kernel shaped distribution |

Graphs built using **5-NN edge construction** on 2D coordinates. Node features are RGB values based on class label.

### Task 2 — Citation Graph Datasets (Planetoid)

| Dataset | Nodes | Classes | Description |
|---|---|---|---|
| Cora | 2,708 | 7 | ML paper citations |
| CiteSeer | 3,327 | 6 | CS paper citations |
| PubMed | 19,717 | 3 | Biomedical paper citations |

---

## Project Structure

```
├── assignment3.py          # Main experiment script
├── requirements.txt        # Python dependencies
├── 2d_datasets/            # 2D CSV datasets
│   ├── moons1.csv
│   ├── spiral1.csv
│   └── halfkernel.csv
├── Cora/                   # Cora raw files
│   ├── cora.content
│   └── cora.cites
├── data/                   # Planetoid datasets (auto-downloaded)
│   ├── CiteSeer/
│   └── PubMed/
├── results/                # Output figures and JSON summaries
│   ├── fig1_datasets.png
│   ├── fig2_knn_graph.png
│   ├── fig3_task1_results.png
│   ├── fig4_predictions.png
│   ├── fig5_loss_task1.png
│   ├── fig6_task2_results.png
│   ├── fig7_loss_task2.png
│   ├── fig8_comparison.png
│   ├── task1_results.json
│   └── task2_results.json
└── Assignment3_report.pdf  # Full written report
```

---

## Requirements

> **Note:** PyTorch Geometric requires PyTorch installed first. Get it from [pytorch.org](https://pytorch.org/get-started/locally/) matching your CUDA version, then run:

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install torch torchvision
pip install torch-geometric
pip install numpy pandas matplotlib scikit-learn
```

---

## Usage

```bash
python assignment3.py
```

The script will:
1. Load and visualize the 2D datasets
2. Build k-NN graphs and train all three GNN models (Task 1)
3. Load citation datasets and train all three GNN models (Task 2)
4. Save all figures and JSON result summaries to `results/`

---

## Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Hidden dim | 64 | Balanced capacity vs. regularization |
| Learning rate | 0.01 | Standard Adam rate |
| Weight decay | 5e-4 | L2 regularization |
| Epochs | 200 | Sufficient convergence across all datasets |
| Dropout | 0.5 / 0.6 | Model-dependent dropout rate |
| k (k-NN) | 5 | Graph sparsity/connectivity balance |

---

**Author:** Harmit Patel
