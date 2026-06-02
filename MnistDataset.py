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
val_c,   val_n,   val_acc   = compute_accuracy(mlp, X_val, y_val)
test_c,  test_n,  test_acc  = compute_accuracy(mlp, X_test, y_test)

print(f"\n── Results (activation: {mlp.activation}) ──")
print(f"  Train Accuracy:      {train_c}/{train_n} ({train_acc:.2f}%)")
print(f"  Validation Accuracy: {val_c}/{val_n} ({val_acc:.2f}%)")
print(f"  Test Accuracy:       {test_c}/{test_n} ({test_acc:.2f}%)")

print("\n── Sample Test Predictions ──")
preds_test = mlp.prediction(X_test)
for i in range(20):
    pc = np.argmax(preds_test[i])
    print(f"  Expected: {y_test[i]}  |  Predicted: {pc}  |  Confidence: {preds_test[i][pc]:.4f}")

n_samples = 20
rows, cols = 4, 5

rng_plot = np.random.default_rng(seed=123)
sample_idx = rng_plot.choice(len(X_test), size=n_samples, replace=False)

fig, axes = plt.subplots(rows, cols, figsize=(12, 10))
fig.suptitle(
    f"MLP MNIST — Activation: {mlp.activation}  |  "
    f"Test Accuracy: {test_acc:.2f}%",
    fontsize=14, fontweight="bold",
)

for ax, idx in zip(axes.flat, sample_idx):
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
plt.savefig("mnist_predictions.png", dpi=150)
plt.show()
print("\nPlot saved to mnist_predictions.png")
