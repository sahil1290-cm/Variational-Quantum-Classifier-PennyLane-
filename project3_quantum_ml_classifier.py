"""
=============================================================
PROJECT 3: Quantum Machine Learning — Variational Classifier
=============================================================
Skills demonstrated:
  - PennyLane hybrid quantum-classical ML
  - Variational Quantum Classifier (VQC)
  - Quantum feature encoding (angle encoding)
  - Classical optimiser loop (gradient descent)
  - Statistical analysis (accuracy, confusion matrix, ROC)
  - Python + PennyLane + NumPy + SciPy

Relevance to Persistent Systems internship:
  - Quantum ML for enterprise AI use cases
  - Demonstrates PennyLane (explicitly listed in requirements)
  - NISQ-era hybrid approach
  - Extensible to anomaly detection in trapped-ion log data
=============================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pennylane as qml
from pennylane import numpy as pnp

print("=" * 60)
print("  QUANTUM ML: VARIATIONAL QUANTUM CLASSIFIER")
print("=" * 60)

np.random.seed(42)

# ── 1. Dataset (Two-Moons — non-linearly separable, small for speed) ──────────
X_raw, y_raw = make_moons(n_samples=80, noise=0.15, random_state=42)
y = np.where(y_raw == 0, -1, 1).astype(float)

scaler = MinMaxScaler(feature_range=(0, np.pi))
X      = scaler.fit_transform(X_raw)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nDataset       : Two-Moons (non-linear)")
print(f"Training size : {len(X_train)}")
print(f"Test size     : {len(X_test)}")
print(f"Features      : {X.shape[1]}  (→ 2 qubits)")

# ── 2. Quantum Device & Circuit ───────────────────────────────────────────────
n_qubits = 2
n_layers  = 2
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="autograd")
def quantum_circuit(params, x):
    """VQC: angle encoding + variational layers."""
    # Encode features
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)
    # Variational layers
    for l in range(n_layers):
        offset = l * n_qubits * 2
        for i in range(n_qubits):
            qml.RY(params[offset + i], wires=i)
        qml.CNOT(wires=[0, 1])
        for i in range(n_qubits):
            qml.RZ(params[offset + n_qubits + i], wires=i)
    return qml.expval(qml.PauliZ(0))

n_params    = n_layers * n_qubits * 2
init_params = pnp.random.uniform(-np.pi, np.pi, n_params, requires_grad=True)

print(f"\nQubits        : {n_qubits}")
print(f"Layers        : {n_layers}")
print(f"Parameters    : {n_params}")

# ── 3. Loss & Prediction ──────────────────────────────────────────────────────
def predict(params, X_set):
    return np.array([float(quantum_circuit(params, x)) for x in X_set])

def mse_loss_fn(params):
    total = pnp.tensor(0.0)
    for i in range(len(X_train)):
        pred  = quantum_circuit(params, X_train[i])
        total = total + (pred - float(y_train[i])) ** 2
    return total / len(X_train)

def accuracy(params, X_set, y_set):
    preds  = predict(params, X_set)
    labels = np.sign(preds)
    return np.mean(labels == y_set)

# ── 4. Training Loop ──────────────────────────────────────────────────────────
print("\n── Training VQC ──")
opt          = qml.GradientDescentOptimizer(stepsize=0.15)
epochs       = 30
train_losses = []
test_losses  = []
train_accs   = []
test_accs    = []

params = init_params.copy()

for epoch in range(epochs):
    params, tr_loss = opt.step_and_cost(mse_loss_fn, params)
    if epoch % 5 == 0 or epoch == epochs - 1:
        te_preds  = predict(params, X_test)
        te_loss   = float(np.mean((te_preds - y_test)**2))
        tr_acc    = accuracy(params, X_train, y_train)
        te_acc    = accuracy(params, X_test,  y_test)
        train_losses.append(float(tr_loss))
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        print(f"Epoch {epoch:3d} | Loss: {float(tr_loss):.4f} | Train Acc: {tr_acc*100:.1f}% | Test Acc: {te_acc*100:.1f}%")

final_train_acc = accuracy(params, X_train, y_train)
final_test_acc  = accuracy(params, X_test,  y_test)
print(f"\nFinal Train Accuracy: {final_train_acc*100:.2f}%")
print(f"Final Test  Accuracy: {final_test_acc*100:.2f}%")

# ── 5. Decision Boundary & Metrics ───────────────────────────────────────────
test_scores = predict(params, X_test)
test_labels = np.sign(test_scores)
cm = confusion_matrix(y_test, test_labels)
print(f"\nConfusion Matrix:\n{cm}")

y_binary = (y_test + 1) / 2
fpr, tpr, _ = roc_curve(y_binary, (test_scores + 1) / 2)
roc_auc = auc(fpr, tpr)
print(f"ROC-AUC: {roc_auc:.4f}")

# Decision boundary grid (coarse for speed)
xx, yy = np.meshgrid(
    np.linspace(0, np.pi, 25),
    np.linspace(0, np.pi, 25)
)
grid = np.c_[xx.ravel(), yy.ravel()]
Z = predict(params, grid).reshape(xx.shape)

# ── 6. Plots ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor("#050510")
fig.suptitle("Quantum ML: Variational Quantum Classifier",
             color="white", fontsize=15, fontweight="bold", y=0.98)

DARK  = "#0b0b1a"
CYAN  = "#00e5ff"
PINK  = "#ff6b9d"
GOLD  = "#ffd166"
GREEN = "#06d6a0"
PURP  = "#b388ff"

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor(DARK)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color="#aaaacc", fontsize=9)
    ax.set_ylabel(ylabel, color="#aaaacc", fontsize=9)
    ax.tick_params(colors="#aaaacc", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a1a33")

# (a) Decision boundary
ax = axes[0, 0]
style_ax(ax, "Quantum Decision Boundary", "Feature 1", "Feature 2")
contour = ax.contourf(xx, yy, Z, levels=30, cmap="RdBu", alpha=0.6)
mask0 = X_test[:, 0][y_test == -1], X_test[:, 1][y_test == -1]
mask1 = X_test[:, 0][y_test == 1],  X_test[:, 1][y_test == 1]
ax.scatter(*mask0, c=CYAN, s=40, label="Class -1", edgecolors="white", linewidths=0.4, zorder=3)
ax.scatter(*mask1, c=PINK, s=40, label="Class +1", edgecolors="white", linewidths=0.4, zorder=3)
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

# (b) Loss curves
ax = axes[0, 1]
style_ax(ax, "Training & Test Loss", "Epoch × 5", "MSE Loss")
ep_x = list(range(0, epochs, 5)) + [epochs - 1]
ax.plot(train_losses, color=CYAN, linewidth=2, label="Train Loss")
ax.plot(test_losses,  color=PINK, linewidth=2, linestyle="--", label="Test Loss")
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

# (c) Accuracy curves
ax = axes[1, 0]
style_ax(ax, "Classification Accuracy", "Checkpoint", "Accuracy")
ax.plot(train_accs, color=GREEN, linewidth=2, marker="o", markersize=4, label="Train Acc")
ax.plot(test_accs,  color=GOLD,  linewidth=2, marker="s", markersize=4, linestyle="--", label="Test Acc")
ax.set_ylim(0, 1.05)
ax.axhline(final_test_acc, color=PURP, linestyle=":", linewidth=1.2,
           label=f"Final Test: {final_test_acc*100:.1f}%")
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

# (d) ROC curve
ax = axes[1, 1]
style_ax(ax, f"ROC Curve  (AUC = {roc_auc:.3f})", "False Positive Rate", "True Positive Rate")
ax.plot(fpr, tpr, color=CYAN, linewidth=2.5, label=f"VQC (AUC={roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="#555577", linestyle="--", linewidth=1, label="Random")
ax.fill_between(fpr, tpr, alpha=0.15, color=CYAN)
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=8)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/project3_quantum_ml_classifier.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("\n✓ Plot saved: project3_quantum_ml_classifier.png")
print("=" * 60)
