# COMP-4740 Assignment 3
# Author: Harmit Patel (110164115)


import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── Reproducibility ────────────────────────────────────────────
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ── All paths relative to the script's own directory ────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)   # make sure cwd == script folder
print(f"Working directory: {SCRIPT_DIR}")

os.makedirs("results", exist_ok=True)

# ── Dataset paths ───────────────────────────────────────────────
CSV_FILES = {
    "moons1":     "2d_datasets/moons1.csv",
    "spiral1":    "2d_datasets/spiral1.csv",
    "halfkernel": "2d_datasets/halfkernel.csv",
}
CORA_FOLDER = "Cora"

# ==============================================================
# BUILD GRAPH FROM CSV
# ==============================================================

def csv_to_graph(filepath):
    """Convert a 2D dataset CSV to a PyG graph object."""
    df = pd.read_csv(filepath)
    cols = df.columns.tolist()
    coords = df[[cols[0], cols[1]]].values.astype(float)
    # Labels: read and convert to int (handles 0.0/1.0 in spiral)
    labels = df[cols[-1]].values.astype(float).astype(int)

    # RGB node features based on class
    features = []
    for label in labels:
        if label == 0:  # Red class
            rgb = [random.randint(128, 255),
                   random.randint(0, 127),
                   random.randint(0, 127)]
        else:           # Blue class
            rgb = [random.randint(0, 127),
                   random.randint(0, 127),
                   random.randint(128, 255)]
        features.append([v / 255.0 for v in rgb])

    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(labels, dtype=torch.long)

    # k-NN edges (k=5, undirected)
    K = 5
    nbrs = NearestNeighbors(n_neighbors=K + 1, metric="euclidean").fit(coords)
    _, indices = nbrs.kneighbors(coords)
    src, dst = [], []
    for i, neighbors in enumerate(indices):
        for j in neighbors[1:]:
            src += [i, j]
            dst += [j, i]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    # 70/30 stratified split
    idx = np.arange(len(labels))
    tr, te = train_test_split(idx, test_size=0.3, random_state=42, stratify=labels)
    train_mask = torch.zeros(len(labels), dtype=torch.bool)
    test_mask  = torch.zeros(len(labels), dtype=torch.bool)
    train_mask[tr] = True
    test_mask[te]  = True

    return (Data(x=x, edge_index=edge_index, y=y,
                 train_mask=train_mask, test_mask=test_mask),
            coords, labels)


# ==============================================================
# LOAD CORA + PLANETOID
# ==============================================================

def load_cora(folder=CORA_FOLDER):
    content_file = os.path.join(folder, "cora.content")
    cites_file   = os.path.join(folder, "cora.cites")

    if not os.path.exists(content_file) or not os.path.exists(cites_file):
        print(f"  ERROR: Cora files not found in {folder}/")
        return None

    paper_ids, features, labels_raw = {}, [], []
    with open(content_file, 'r') as f:
        for i, line in enumerate(f):
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            paper_ids[parts[0]] = i
            features.append([int(v) for v in parts[1:-1]])
            labels_raw.append(parts[-1])

    le = LabelEncoder()
    labels = le.fit_transform(labels_raw)
    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(labels,   dtype=torch.long)

    src, dst = [], []
    with open(cites_file, 'r') as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2 and parts[0] in paper_ids and parts[1] in paper_ids:
                a, b = paper_ids[parts[0]], paper_ids[parts[1]]
                src += [a, b]; dst += [b, a]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    n = len(labels)
    tr, te = train_test_split(np.arange(n), test_size=0.3, random_state=42, stratify=labels)
    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[tr] = True; test_mask[te] = True

    print(f"  Cora: {n} nodes, {x.shape[1]} features, {len(le.classes_)} classes")
    return Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, test_mask=test_mask)


def load_planetoid(name):
    try:
        dataset = Planetoid(root="./data", name=name)
        data = dataset[0]
        n = data.num_nodes
        tr, te = train_test_split(np.arange(n), test_size=0.3,
                                  random_state=42, stratify=data.y.numpy())
        data.train_mask = torch.zeros(n, dtype=torch.bool)
        data.test_mask  = torch.zeros(n, dtype=torch.bool)
        data.train_mask[tr] = True; data.test_mask[te] = True
        print(f"  {name}: {n} nodes, {data.num_node_features} features, "
              f"{dataset.num_classes} classes")
        return data
    except Exception as e:
        print(f"  ERROR loading {name}: {e}")
        return None


# ==============================================================
# MODELS
# ==============================================================

# Baseline GNN — GraphSAGE (Hamilton et al. 2017)
# Paper: https://arxiv.org/abs/1706.02216
# Code:  https://github.com/williamleif/GraphSAGE
class BaselineGNN(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, out_ch)

    def forward(self, data):
        x, ei = data.x, data.edge_index
        x = F.relu(self.conv1(x, ei))
        x = F.dropout(x, p=0.5, training=self.training)
        return F.log_softmax(self.conv2(x, ei), dim=1)


# GCN (Kipf & Welling 2017)
# Paper: https://arxiv.org/abs/1609.02907
# Code:  https://github.com/tkipf/gcn
class GCN(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hidden)
        self.conv2 = GCNConv(hidden, out_ch)

    def forward(self, data):
        x, ei = data.x, data.edge_index
        x = F.relu(self.conv1(x, ei))
        x = F.dropout(x, p=0.5, training=self.training)
        return F.log_softmax(self.conv2(x, ei), dim=1)


# GAT (Veličković et al. 2018)
# Paper: https://arxiv.org/abs/1710.10903
# Code:  https://github.com/PetarV-/GAT
class GAT(torch.nn.Module):
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = GATConv(in_ch, hidden, heads=8, dropout=0.6)
        self.conv2 = GATConv(hidden * 8, out_ch, heads=1, concat=False, dropout=0.6)

    def forward(self, data):
        x, ei = data.x, data.edge_index
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, ei))
        x = F.dropout(x, p=0.6, training=self.training)
        return F.log_softmax(self.conv2(x, ei), dim=1)


# ==============================================================
# TRAIN + EVALUATE
# ==============================================================

def run_model(data, ModelClass, epochs=200):
    """Train and evaluate a GNN model.

    Hyperparameters:
      hidden_dim = 64   — balanced capacity/regularisation
      lr         = 0.01 — standard Adam rate
      weight_decay=5e-4 — L2 regularisation
      epochs     = 200  — sufficient convergence for all datasets
    """
    in_dim, out_dim = data.x.shape[1], int(data.y.max()) + 1
    model = ModelClass(in_dim, 64, out_dim)
    opt   = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out  = model(data)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward(); opt.step()
        losses.append(loss.item())
        if epoch % 50 == 0:
            print(f"    epoch {epoch:3d}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(data).argmax(dim=1)

    tr_acc = accuracy_score(data.y[data.train_mask].numpy(),
                            preds[data.train_mask].numpy())
    te_acc = accuracy_score(data.y[data.test_mask].numpy(),
                            preds[data.test_mask].numpy())
    te_f1  = f1_score(data.y[data.test_mask].numpy(),
                      preds[data.test_mask].numpy(), average="weighted")

    return tr_acc, te_acc, te_f1, losses, model


# ==============================================================
# FIGURES
# ==============================================================

def plot_datasets(raw_data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (coords, labels)) in zip(axes, raw_data.items()):
        colors = ["red" if l == 0 else "blue" for l in labels]
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=10, alpha=0.6)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.suptitle("Figure 1: 2D Datasets (Red=Class 0, Blue=Class 1)", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/fig1_datasets.png", dpi=150); plt.close()
    print("  Saved: results/fig1_datasets.png")


def plot_knn_graph(raw_data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    K = 5
    for ax, (name, (coords, labels)) in zip(axes, raw_data.items()):
        sub = coords[:120]; slbl = labels[:120]
        nbrs = NearestNeighbors(n_neighbors=K+1, metric="euclidean").fit(sub)
        _, idx = nbrs.kneighbors(sub)
        for i, neighbors in enumerate(idx):
            for j in neighbors[1:]:
                ax.plot([sub[i,0], sub[j,0]], [sub[i,1], sub[j,1]],
                        color="gray", lw=0.4, alpha=0.4)
        colors = ["red" if l==0 else "blue" for l in slbl]
        ax.scatter(sub[:,0], sub[:,1], c=colors, s=18, zorder=3)
        ax.set_title(f"{name} — {K}-NN", fontsize=11)
    fig.suptitle(f"Figure 2: Graph Construction (k={K} nearest neighbours)", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/fig2_knn_graph.png", dpi=150); plt.close()
    print("  Saved: results/fig2_knn_graph.png")


def plot_results_table(all_results, filename, title):
    rows = []
    for ds, results in all_results.items():
        best = max(r["test_acc"] for r in results)
        for r in results:
            rows.append([ds, r["model"],
                         f"{r['train_acc']:.4f}",
                         f"{r['test_acc']:.4f}",
                         f"{r['test_f1']:.4f}",
                         r["test_acc"] == best])
    fig, ax = plt.subplots(figsize=(12, 0.6*len(rows)+2))
    ax.axis("off")
    tbl = ax.table(cellText=[r[:5] for r in rows],
                   colLabels=["Dataset","Model","Train Acc","Test Acc","Test F1"],
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 1.9)
    for col in range(5):
        tbl[0,col].set_facecolor("#2c3e50")
        tbl[0,col].set_text_props(color="white", fontweight="bold")
    for i, row in enumerate(rows, start=1):
        for col in range(5):
            if row[5]:
                tbl[i,col].set_facecolor("#d5f5e3")
                tbl[i,col].set_text_props(fontweight="bold")
            elif i % 2 == 0:
                tbl[i,col].set_facecolor("#f5f5f5")
    fig.suptitle(title+"\n(green = best per dataset)", fontsize=12, y=0.98)
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: results/{filename}")


def plot_predictions(pred_data):
    model_names = list(list(pred_data.values())[0][2].keys())
    datasets    = list(pred_data.keys())
    fig, axes = plt.subplots(len(datasets), len(model_names),
                             figsize=(5*len(model_names), 4*len(datasets)))
    for di, ds in enumerate(datasets):
        coords, labels, mdict = pred_data[ds]
        for mi, mname in enumerate(model_names):
            ax = axes[di][mi]
            model, data = mdict[mname]
            model.eval()
            with torch.no_grad():
                preds = model(data).argmax(dim=1).numpy()
            correct = preds == data.y.numpy()
            ax.scatter(coords[:,0], coords[:,1],
                       c=["green" if c else "red" for c in correct],
                       s=10, alpha=0.6)
            ax.set_title(f"{ds} | {mname}\nacc={correct.mean():.4f}", fontsize=9)
    fig.suptitle("Figure 4: Predictions (Green=Correct, Red=Wrong)", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/fig4_predictions.png", dpi=150); plt.close()
    print("  Saved: results/fig4_predictions.png")


def plot_loss_curves(all_losses, filename, title):
    datasets    = list(all_losses.keys())
    model_names = list(list(all_losses.values())[0].keys())
    fig, axes = plt.subplots(len(datasets), len(model_names),
                             figsize=(5*len(model_names), 3.5*len(datasets)))
    if len(datasets) == 1:
        axes = [axes]
    for di, ds in enumerate(datasets):
        for mi, mname in enumerate(model_names):
            ax = axes[di][mi] if len(datasets) > 1 else axes[0][mi]
            ax.plot(all_losses[ds][mname], lw=1.5)
            ax.set_title(f"{ds} — {mname}", fontsize=9)
            ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=150); plt.close()
    print(f"  Saved: results/{filename}")


def plot_comparison(task1_results):
    # Best test accuracies from Assignments 1 & 2 (from your reports)
    a1 = {"moons1": 0.9990, "spiral1": 0.9950, "halfkernel": 1.0000}
    a2 = {"moons1": 0.9980, "spiral1": 0.9430, "halfkernel": 0.9640}
    a3 = {ds: max(r["test_acc"] for r in rs) for ds, rs in task1_results.items()}
    datasets = list(a1.keys())
    x = np.arange(len(datasets)); w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x-w, [a1[d] for d in datasets], w, label="Assignment 1 (k-NN/SVM)")
    ax.bar(x,   [a2[d] for d in datasets], w, label="Assignment 2 (MLP)")
    ax.bar(x+w, [a3[d] for d in datasets], w, label="Assignment 3 (Best GNN)")
    ax.set_xticks(x); ax.set_xticklabels(datasets)
    ax.set_ylim(0.8, 1.03); ax.set_ylabel("Test Accuracy")
    ax.set_title("Figure 8: Best Test Accuracy — Assignments 1 vs 2 vs 3")
    ax.legend()
    for i, d in enumerate(datasets):
        for offset, vals in [(-w, a1), (0, a2), (w, a3)]:
            ax.text(i+offset, vals[d]+0.002, f"{vals[d]:.4f}",
                    ha='center', va='bottom', fontsize=7.5)
    plt.tight_layout()
    plt.savefig("results/fig8_comparison.png", dpi=150); plt.close()
    print("  Saved: results/fig8_comparison.png")


# ==============================================================
# TASK 1
# ==============================================================

def run_task1():
    print("\n" + "="*60)
    print("TASK 1: 2D Datasets")
    print("="*60)

    models = {
        "GraphSAGE (Baseline)": BaselineGNN,
        "GCN":                  GCN,
        "GAT":                  GAT,
    }

    # Check files exist
    for name, path in CSV_FILES.items():
        if not os.path.exists(path):
            print(f"ERROR: {path} not found. Place CSV in 2d_datasets/ folder.")
            return {}

    # Load raw data for visualisation
    raw_data = {}
    for name, path in CSV_FILES.items():
        df = pd.read_csv(path)
        cols = df.columns.tolist()
        coords = df[[cols[0], cols[1]]].values.astype(float)
        labels = df[cols[-1]].values.astype(float).astype(int)
        raw_data[name] = (coords, labels)

    plot_datasets(raw_data)
    plot_knn_graph(raw_data)

    all_results, all_losses, pred_data = {}, {}, {}

    for ds_name, path in CSV_FILES.items():
        print(f"\n  Dataset: {ds_name}")
        data, coords, labels = csv_to_graph(path)
        print(f"    Nodes: {data.num_nodes}, Edges: {data.num_edges}")

        ds_results, ds_losses, ds_models = [], {}, {}
        for mname, MClass in models.items():
            print(f"\n    Training {mname}...")
            tr, te, f1, losses, model = run_model(data, MClass)
            print(f"      Train={tr:.4f}  Test={te:.4f}  F1={f1:.4f}")
            ds_results.append({"model": mname,
                                "train_acc": round(tr,4),
                                "test_acc":  round(te,4),
                                "test_f1":   round(f1,4)})
            ds_losses[mname]  = losses
            ds_models[mname]  = (model, data)

        all_results[ds_name] = ds_results
        all_losses[ds_name]  = ds_losses
        pred_data[ds_name]   = (coords, labels, ds_models)

    plot_predictions(pred_data)
    plot_loss_curves(all_losses, "fig5_loss_task1.png",
                     "Figure 5: Task 1 Training Loss Curves")
    plot_results_table(all_results, "fig3_task1_results.png",
                       "Figure 3: Task 1 Results on 2D Datasets")
    plot_comparison(all_results)

    # Summary
    print("\nTASK 1 SUMMARY")
    print(f"{'':1}{'Dataset':<13}{'Model':<22}{'Train':>7}{'Test':>7}{'F1':>7}")
    print("-"*60)
    for ds, rs in all_results.items():
        best = max(r['test_acc'] for r in rs)
        for r in rs:
            m = "*" if r['test_acc'] == best else " "
            print(f" {m} {ds:<11} {r['model']:<22} "
                  f"{r['train_acc']:>7.4f} {r['test_acc']:>7.4f} {r['test_f1']:>7.4f}")

    with open("results/task1_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    return all_results


# ==============================================================
# TASK 2
# ==============================================================

def run_task2():
    print("\n" + "="*60)
    print("TASK 2: Publication Datasets (Cora, CiteSeer, PubMed)")
    print("="*60)

    models = {
        "GraphSAGE (Baseline)": BaselineGNN,
        "GCN":                  GCN,
        "GAT":                  GAT,
    }

    datasets = {}
    print("\n  Loading Cora...")
    d = load_cora(); 
    if d: datasets["Cora"] = d

    print("\n  Loading CiteSeer...")
    d = load_planetoid("CiteSeer")
    if d: datasets["CiteSeer"] = d

    print("\n  Loading PubMed...")
    d = load_planetoid("PubMed")
    if d: datasets["PubMed"] = d

    if not datasets:
        print("ERROR: No datasets loaded."); return {}

    all_results, all_losses = {}, {}
    for ds_name, data in datasets.items():
        print(f"\n  Dataset: {ds_name}")
        print(f"    Nodes: {data.num_nodes}, Edges: {data.num_edges}, "
              f"Features: {data.num_node_features}")
        ds_results, ds_losses = [], {}
        for mname, MClass in models.items():
            print(f"\n    Training {mname}...")
            tr, te, f1, losses, model = run_model(data, MClass)
            print(f"      Train={tr:.4f}  Test={te:.4f}  F1={f1:.4f}")
            ds_results.append({"model": mname,
                                "train_acc": round(tr,4),
                                "test_acc":  round(te,4),
                                "test_f1":   round(f1,4)})
            ds_losses[mname] = losses
        all_results[ds_name] = ds_results
        all_losses[ds_name]  = ds_losses

    plot_loss_curves(all_losses, "fig7_loss_task2.png",
                     "Figure 7: Task 2 Training Loss Curves")
    plot_results_table(all_results, "fig6_task2_results.png",
                       "Figure 6: Task 2 Results on Publication Datasets")

    print("\nTASK 2 SUMMARY")
    print(f"{'':1}{'Dataset':<12}{'Model':<22}{'Train':>7}{'Test':>7}{'F1':>7}")
    print("-"*60)
    for ds, rs in all_results.items():
        best = max(r['test_acc'] for r in rs)
        for r in rs:
            m = "*" if r['test_acc'] == best else " "
            print(f" {m} {ds:<10} {r['model']:<22} "
                  f"{r['train_acc']:>7.4f} {r['test_acc']:>7.4f} {r['test_f1']:>7.4f}")

    with open("results/task2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    return all_results


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":
    print("COMP-4740 Assignment 3 — GNN Node Classification")
    print("="*60)
    task1_results = run_task1()
    task2_results = run_task2()
    print("\n" + "="*60)
    print("DONE. All results saved to results/")
    for f in sorted(os.listdir("results")):
        sz = os.path.getsize(os.path.join("results", f)) // 1024
        print(f"  {f} ({sz} KB)")