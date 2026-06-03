from MLP_optimized import MultiLayerPerceptron, ReLU, Sigmoid, Softmax
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

(X_all_train, y_all_train), (X_test_orig, y_test_orig) = mnist.load_data()

X_full = np.concatenate([X_all_train, X_test_orig], axis=0)
y_full = np.concatenate([y_all_train, y_test_orig], axis=0)

X_full = X_full.reshape(X_full.shape[0], 784) / 255.0

N = X_full.shape[0] 
rng = np.random.default_rng(seed=42)
indices = rng.permutation(N)

n_train = int(N * 0.70)
n_val   = int(N * 0.15)

idx_train = indices[:n_train]
idx_val   = indices[n_train:n_train + n_val]
idx_test  = indices[n_train + n_val:]

X_train, y_train = X_full[idx_train], y_full[idx_train]
X_val,   y_val   = X_full[idx_val],   y_full[idx_val]
X_test,  y_test  = X_full[idx_test],  y_full[idx_test]

y_train_oh = to_categorical(y_train, 10)
y_val_oh   = to_categorical(y_val, 10)
y_test_oh  = to_categorical(y_test, 10)

print(f"Train:      {X_train.shape[0]:>6} samples")
print(f"Validation: {X_val.shape[0]:>6} samples")
print(f"Test:       {X_test.shape[0]:>6} samples")

mlp = MultiLayerPerceptron(
    layer_sizes=[784, 128, 10],
    activation=ReLU(),
    learning_rate=0.1,
    seed=42,
)

history = mlp.train(
    X_train, y_train_oh,
    X_val=X_val, y_val=y_val_oh,
    epochs=1000,
    verbose=True,
)

def compute_accuracy(model, X, y_labels):
    preds = model.prediction(X)
    predicted_classes = np.argmax(preds, axis=1)
    correct = np.sum(predicted_classes == y_labels)
    return correct, len(y_labels), correct / len(y_labels) * 100

train_c, train_n, train_acc = compute_accuracy(mlp, X_train, y_train)
val_c, val_n, val_acc = compute_accuracy(mlp, X_val, y_val)
test_c, test_n, test_acc = compute_accuracy(mlp, X_test, y_test)

print(f"  RESULTADOS FINALES  (activación: {mlp.activation})")
print(f"{'═'*60}")
print(f"  Entrenamiento (70%): {train_c}/{train_n} ({train_acc:.2f}%)")
print(f"  Validación (15%): {val_c}/{val_n} ({val_acc:.2f}%)")
print(f"  Test (15%): {test_c}/{test_n} ({test_acc:.2f}%)")

n_samples = 20
rows, cols = 4, 5

preds_val = mlp.prediction(X_val)

rng_val_plot = np.random.default_rng()
val_sample_idx = rng_val_plot.choice(len(X_val), size=n_samples, replace=False)

print(f"Predicciones sobre VALIDACIÓN")
for i, idx in enumerate(val_sample_idx):
    pc = np.argmax(preds_val[idx])
    marca = "✓" if y_val[idx] == pc else "✗"
    print(f"{marca}  Esperado: {y_val[idx]} | Predicho: {pc} | Confianza: {preds_val[idx][pc]:.4f}")

fig1, axes1 = plt.subplots(rows, cols, figsize=(12, 10))
fig1.suptitle(
    f"VALIDACIÓN — Activación: {mlp.activation}  |  "
    f"Val Accuracy: {val_acc:.2f}%",
    fontsize=13, fontweight="bold",
)

for ax, idx in zip(axes1.flat, val_sample_idx):
    img = X_val[idx].reshape(28, 28)
    expected = int(y_val[idx])
    predicted = int(np.argmax(preds_val[idx]))
    confidence = preds_val[idx][predicted]

    ax.imshow(img, cmap="gray")
    ax.axis("off")

    is_correct = expected == predicted
    color = "#2e7d32" if is_correct else "#c62828"
    ax.set_title(
        f"Esperado: {expected}\nPredicción: {predicted} ({confidence:.1%})",
        fontsize=9, color=color, fontweight="bold",
    )

plt.tight_layout()
plt.savefig("mnist_val_predictions.png", dpi=150)
plt.show()
print("Plot guardado: mnist_val_predictions.png")

preds_test = mlp.prediction(X_test)

rng_test_plot = np.random.default_rng(seed=123)
test_sample_idx = rng_test_plot.choice(len(X_test), size=n_samples, replace=False)

print(f"Evaluación final sobre TEST")
for i, idx in enumerate(test_sample_idx):
    pc = np.argmax(preds_test[idx])
    marca = "✓" if y_test[idx] == pc else "✗"
    print(f"  {marca}  Esperado: {y_test[idx]}  |  Predicho: {pc}  |  Confianza: {preds_test[idx][pc]:.4f}")

fig2, axes2 = plt.subplots(rows, cols, figsize=(12, 10))
fig2.suptitle(
    f"Test Final — Activación: {mlp.activation}  |  Test Accuracy: {test_acc:.2f}%",
    fontsize=13, fontweight="bold",
)

for ax, idx in zip(axes2.flat, test_sample_idx):
    img = X_test[idx].reshape(28, 28)
    expected = int(y_test[idx])
    predicted = int(np.argmax(preds_test[idx]))
    confidence = preds_test[idx][predicted]

    ax.imshow(img, cmap="gray")
    ax.axis("off")

    is_correct = expected == predicted
    color = "#2e7d32" if is_correct else "#c62828"
    ax.set_title(
        f"Esperado: {expected}\nPredicción: {predicted} ({confidence:.1%})",
        fontsize=9, color=color, fontweight="bold",
    )

plt.tight_layout()
plt.savefig("mnist_test_predictions.png", dpi=150)
plt.show()
print("Plot guardado: mnist_test_predictions.png")