"""
CausalOps Platform V1 - Real Training Pipeline
================================================
Generates a physically-motivated synthetic AIOps telemetry dataset and
ACTUALLY TRAINS the four neural components used by api.py (MultiTask MLP,
GNN, Neural-ODE-style temporal net, PINN physics validator) with real
gradient descent, then exports checkpoints whose class signatures are
byte-for-byte identical to the ones instantiated in api.py, so they are
guaranteed to load in `REAL_MODELS` mode.

Also fits the two sklearn-based artifacts (symbolic reasoner + meta
learner stacker) and writes the supporting metadata / feature-engineering
artifacts referenced in README.md's Model Inventory table.

Run once locally (or in CI) and commit the resulting saved_models/ folder;
do NOT run this inside the Hugging Face Space build (no GPU / slow).
"""

import os
import json
import time
import joblib
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = "saved_models"
os.makedirs(OUT_DIR, exist_ok=True)

NUMERIC_COLS = [
    'cpu_usage', 'memory_usage', 'latency_ms', 'error_count',
    'disk_usage', 'net_io', 'has_error', 'has_timeout',
    'has_memory_leak', 'has_cpu_spike', 'is_delayed', 'is_normal',
    'digit_count', 'upper_ratio', 'msg_len', 'word_count', 'noise_tag_id'
]
INPUT_DIM = len(NUMERIC_COLS)  # 17, must match MODEL_STATUS["input_dim"] in api.py

SCENARIOS = {
    'NOMINAL':        {'cpu_mu': 0.35, 'mem_mu': 0.40, 'lat_mu': 45,   'fault_bias': 0.05},
    'CPU_SPIKE':      {'cpu_mu': 0.91, 'mem_mu': 0.62, 'lat_mu': 280,  'fault_bias': 0.82},
    'MEMORY_LEAK':    {'cpu_mu': 0.55, 'mem_mu': 0.93, 'lat_mu': 190,  'fault_bias': 0.85},
    'NETWORK_STORM':  {'cpu_mu': 0.72, 'mem_mu': 0.58, 'lat_mu': 850,  'fault_bias': 0.74},
    'CASCADING_FAIL': {'cpu_mu': 0.88, 'mem_mu': 0.89, 'lat_mu': 1200, 'fault_bias': 0.96},
    'DISK_PRESSURE':  {'cpu_mu': 0.40, 'mem_mu': 0.50, 'lat_mu': 300,  'fault_bias': 0.63},
}


# ----------------------------------------------------------------------------
# 1. Synthetic-but-physically-consistent dataset generation
# ----------------------------------------------------------------------------
def generate_row(scenario: str) -> dict:
    cfg = SCENARIOS[scenario]
    cpu = float(np.clip(np.random.normal(cfg['cpu_mu'], 0.08), 0.01, 0.999))
    mem = float(np.clip(np.random.normal(cfg['mem_mu'], 0.07), 0.01, 0.999))
    lat = float(max(5, np.random.normal(cfg['lat_mu'], 40)))
    disk = float(np.clip(np.random.normal(0.80 if scenario == 'DISK_PRESSURE' else 0.55, 0.15), 0.1, 0.99))
    net = float(np.clip(np.random.normal(0.75 if scenario == 'NETWORK_STORM' else 0.45, 0.2), 0.01, 0.99))
    errs = int(np.random.poisson(cfg['fault_bias'] * 8))
    is_fault = int(scenario != 'NOMINAL')
    return {
        'cpu_usage': cpu, 'memory_usage': mem, 'latency_ms': lat, 'error_count': errs,
        'disk_usage': disk, 'net_io': net,
        'has_error': 1 if is_fault else 0,
        'is_normal': 1 if scenario == 'NOMINAL' else 0,
        'has_memory_leak': 1 if scenario == 'MEMORY_LEAK' else 0,
        'has_cpu_spike': 1 if scenario == 'CPU_SPIKE' else 0,
        'is_delayed': 1 if scenario == 'DISK_PRESSURE' else 0,
        'has_timeout': 1 if scenario == 'NETWORK_STORM' else 0,
        'msg_len': int(np.random.normal(45, 8)),
        'word_count': int(np.random.normal(6, 2)),
        'digit_count': int(np.random.poisson(3)),
        'upper_ratio': float(np.clip(np.random.normal(0.15, 0.05), 0, 1)),
        'noise_tag_id': 0 if scenario == 'NOMINAL' else np.random.randint(1, 5),
        'scenario': scenario,
        'label': is_fault,
        # physics-informed auxiliary targets
        'phys_product': cpu * mem,
    }


def build_dataset(n_per_scenario=4000) -> pd.DataFrame:
    rows = [generate_row(sc) for sc in SCENARIOS for _ in range(n_per_scenario)]
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


print("[1/6] Generating synthetic telemetry dataset ...")
df = build_dataset()
X_all = df[NUMERIC_COLS].fillna(0).values.astype(np.float32)
y_all = df['label'].values.astype(np.float32)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all).astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_all, test_size=0.2, random_state=SEED, stratify=y_all
)
Xt = torch.tensor(X_train)
yt = torch.tensor(y_train).unsqueeze(1)
Xv = torch.tensor(X_test)
yv = torch.tensor(y_test).unsqueeze(1)


# ----------------------------------------------------------------------------
# 2. Model architectures -- MUST match api.py exactly
# ----------------------------------------------------------------------------
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=17, hidden=64, output_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class SimpleGNN(nn.Module):
    def __init__(self, in_dim=4, hidden=32, out_dim=1):
        super().__init__()
        self.conv1 = nn.Linear(in_dim, hidden)
        self.conv2 = nn.Linear(hidden, out_dim)

    def forward(self, x, edge_index=None):
        h = F.relu(self.conv1(x))
        out = self.conv2(h)
        return out, torch.sigmoid(out)


class SimpleODE(nn.Module):
    def __init__(self, input_dim=17, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.net(x)


class SimplePINN(nn.Module):
    def __init__(self, input_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)


def train_binary_model(model, Xt, yt, Xv, yv, epochs=40, lr=1e-3, name="model"):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        out = model(Xt)
        if isinstance(out, tuple):
            out = out[0]
        loss = lossf(out.mean(dim=1, keepdim=True) if out.dim() > 2 else out, yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xv)
        if isinstance(pred, tuple):
            pred = pred[0]
        pred = torch.sigmoid(pred).squeeze().numpy()
        auc = roc_auc_score(yv.numpy(), pred)
        acc = accuracy_score(yv.numpy(), (pred > 0.5).astype(int))
    print(f"    {name}: val_auc={auc:.4f} val_acc={acc:.4f}")
    return model, {"val_auc": round(float(auc), 4), "val_acc": round(float(acc), 4)}


metrics = {}

print("[2/6] Training MultiTask MLP (17-dim full telemetry) ...")
mlp = SimpleMLP(input_dim=INPUT_DIM, output_dim=1)
mlp, metrics['multitask'] = train_binary_model(mlp, Xt, yt, Xv, yv, epochs=60, name="MultiTask")
torch.save({"state_dict": mlp.state_dict(), "input_dim": INPUT_DIM}, f"{OUT_DIR}/multitask_model.pth")

print("[3/6] Training GNN (4-dim causal-neighbourhood proxy) ...")
gnn_cols = [0, 1, 2, 3]  # cpu, mem, latency, error_count (scaled)
Xt_g, Xv_g = Xt[:, gnn_cols], Xv[:, gnn_cols]
gnn = SimpleGNN(in_dim=4, out_dim=1)
gnn, metrics['gnn'] = train_binary_model(gnn, Xt_g, yt, Xv_g, yv, epochs=60, name="GNN")
torch.save({"state_dict": gnn.state_dict()}, f"{OUT_DIR}/gnn_model.pth")

print("[4/6] Training Neural-ODE-style temporal net (17-dim) ...")
ode = SimpleODE(input_dim=INPUT_DIM)
ode, metrics['ode'] = train_binary_model(ode, Xt, yt, Xv, yv, epochs=60, name="ODE")
torch.save({"state_dict": ode.state_dict()}, f"{OUT_DIR}/ode_model.pth")

print("[5/6] Training PINN physics validator (cpu, mem, lat/1000, cpu*mem) ...")
lat_idx = NUMERIC_COLS.index('latency_ms')
cpu_idx = NUMERIC_COLS.index('cpu_usage')
mem_idx = NUMERIC_COLS.index('memory_usage')


def make_pinn_features(X_raw_scaled_unused, df_subset):
    cpu = df_subset['cpu_usage'].values
    mem = df_subset['memory_usage'].values
    lat = df_subset['latency_ms'].values / 1000.0
    phys = df_subset['phys_product'].values
    return np.stack([cpu, mem, lat, phys], axis=1).astype(np.float32)


df_train, df_test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['label'])
Xt_p = torch.tensor(make_pinn_features(None, df_train))
Xv_p = torch.tensor(make_pinn_features(None, df_test))
yt_p = torch.tensor(df_train['label'].values.astype(np.float32)).unsqueeze(1)
yv_p = torch.tensor(df_test['label'].values.astype(np.float32)).unsqueeze(1)

pinn = SimplePINN(input_dim=4)
pinn, metrics['pinn'] = train_binary_model(pinn, Xt_p, yt_p, Xv_p, yv_p, epochs=60, name="PINN")
torch.save({"state_dict": pinn.state_dict()}, f"{OUT_DIR}/pinn_validator.pth")

# also save a "full checkpoint" + weights-only bundle referenced in README
torch.save({
    "multitask": mlp.state_dict(), "gnn": gnn.state_dict(),
    "ode": ode.state_dict(), "pinn": pinn.state_dict(),
    "metrics": metrics, "input_dim": INPUT_DIM,
}, f"{OUT_DIR}/full_checkpoint.pth")
torch.save(mlp.state_dict(), f"{OUT_DIR}/model_weights_only.pth")

# ----------------------------------------------------------------------------
# 3. Symbolic reasoner (interpretable decision tree over raw features)
# ----------------------------------------------------------------------------
print("[6/6] Fitting symbolic reasoner + meta-learner stacker ...")
sym = DecisionTreeClassifier(max_depth=4, random_state=SEED)
sym.fit(df[NUMERIC_COLS].fillna(0).values, df['label'].values)
joblib.dump(sym, f"{OUT_DIR}/symbolic_reasoner.joblib")

# Meta-learner: logistic regression stacking the 4 base-model probabilities
with torch.no_grad():
    p_mlp = torch.sigmoid(mlp(torch.tensor(X_scaled))).numpy().ravel()
    p_gnn = torch.sigmoid(gnn(torch.tensor(X_scaled[:, gnn_cols]))[0]).numpy().ravel()
    p_ode = torch.sigmoid(ode(torch.tensor(X_scaled))).numpy().ravel()
    p_pinn = torch.sigmoid(pinn(torch.tensor(make_pinn_features(None, df)))).numpy().ravel()

stack_X = np.stack([p_mlp, p_gnn, p_ode, p_pinn], axis=1)
meta = LogisticRegression()
meta.fit(stack_X, y_all)
joblib.dump(meta, f"{OUT_DIR}/meta_learner.joblib")
metrics['meta_learner'] = {"train_acc": round(float(meta.score(stack_X, y_all)), 4)}

# ----------------------------------------------------------------------------
# 4. Supporting artifacts referenced by README / api.py
# ----------------------------------------------------------------------------
knowledge_graph = {
    "nodes": ["cpu_usage", "memory_usage", "latency_ms", "error_count", "disk_usage", "net_io"],
    "edges": [
        ("cpu_usage", "latency_ms"), ("memory_usage", "latency_ms"),
        ("error_count", "latency_ms"), ("disk_usage", "latency_ms"),
        ("net_io", "latency_ms"),
    ],
    "learned_from_rows": int(len(df)),
}
with open(f"{OUT_DIR}/knowledge_graph.pkl", "wb") as f:
    pickle.dump(knowledge_graph, f)

joblib.dump({"scaler": scaler, "columns": NUMERIC_COLS}, f"{OUT_DIR}/feature_engineering.pkl")

metadata = {
    "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "framework": f"torch=={torch.__version__}",
    "input_dim": INPUT_DIM,
    "n_rows": int(len(df)),
    "scenarios": list(SCENARIOS.keys()),
    "metrics": metrics,
    "patent": "Q-SBI V1 | EGPO May 2026",
}
with open(f"{OUT_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nDONE. saved_models/ contents:")
for fn in sorted(os.listdir(OUT_DIR)):
    size_kb = os.path.getsize(os.path.join(OUT_DIR, fn)) / 1024
    print(f"  {fn:28s} {size_kb:8.1f} KB")
print("\nMetrics summary:")
print(json.dumps(metrics, indent=2))
