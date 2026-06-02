import numpy as np
from abc import ABC, abstractmethod

class ActivationFunction(ABC):

    @abstractmethod
    def forward(self, z: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def derivative(self, a: np.ndarray) -> np.ndarray:
        ...

    def __repr__(self):
        return self.__class__.__name__

class Sigmoid(ActivationFunction):
    def forward(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    def derivative(self, a: np.ndarray) -> np.ndarray:
        return a * (1.0 - a)

class ReLU(ActivationFunction):
    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def derivative(self, a: np.ndarray) -> np.ndarray:
        return (a > 0).astype(a.dtype)


class Tanh(ActivationFunction):
    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z)

    def derivative(self, a: np.ndarray) -> np.ndarray:
        return 1.0 - a ** 2

class MultiLayerPerceptron:
    def __init__(
        self,
        layer_sizes: list,
        activation: ActivationFunction = None,
        learning_rate: float = 0.1,
        seed: int = 42,
    ):
        np.random.seed(seed)
        self.layer_sizes = layer_sizes
        self.lr = learning_rate
        self.num_layers = len(layer_sizes)
        self.activation = activation or Sigmoid()
        self.weights = [
            np.random.randn(layer_sizes[i], layer_sizes[i + 1])
            * np.sqrt(1.0 / layer_sizes[i])
            for i in range(self.num_layers - 1)
        ]
        self.biases = [
            np.zeros((1, layer_sizes[i + 1]))
            for i in range(self.num_layers - 1)
        ]

    def forward(self, x: np.ndarray):
        activations = [x]
        a = x
        for W, b in zip(self.weights, self.biases):
            z = a @ W + b
            a = self.activation.forward(z)
            activations.append(a)
        return activations
    
    def backward(self, activations: list, y: np.ndarray):
        n = y.shape[0]
        dW = [None] * (self.num_layers - 1)
        db = [None] * (self.num_layers - 1)

        delta = (activations[-1] - y) * self.activation.derivative(activations[-1])
        for i in reversed(range(self.num_layers - 1)):
            dW[i] = activations[i].T @ delta / n
            db[i] = delta.mean(axis=0, keepdims=True)

            if i > 0:
                delta = (delta @ self.weights[i].T) * self.activation.derivative(activations[i])
        
        for i in range(self.num_layers - 1):
            self.weights[i] -= self.lr * dW[i]
            self.biases[i] -= self.lr * db[i]
    
    @staticmethod
    def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean((y_pred - y_true) ** 2))
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, verbose: bool = True):
        history = []
        for epoch in range(1, epochs + 1):
            activations = self.forward(X)
            loss = self.mse_loss(activations[-1], y)
            history.append(loss)

            self.backward(activations, y)

            if verbose and (epoch % (epochs // 10) == 0 or epoch == 1):
                print(f"Epoch {epoch:>6} / {epochs}  |  Loss: {loss:.6f}")
        return history
    
    def prediction(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1]
    

if __name__ == "__main__":
    # Simple XOR dataset
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    # Simple AND dataset
    # X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    # y = np.array([[0], [0], [0], [1]])

    # Simple OR dataset
    # X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    # y = np.array([[0], [1], [1], [1]])

    # Swap activation here: Sigmoid(), ReLU(), Tanh()
    mlp = MultiLayerPerceptron(
        layer_sizes=[2, 4, 1],
        activation=ReLU(),
        learning_rate=0.5,
        seed=42,
    )
    history = mlp.train(X, y, epochs=10_000, verbose=True)
 
    print(f"\n── Predictions (activation: {mlp.activation}) ──")
    preds = mlp.prediction(X)
    for xi, yi, pi in zip(X, y, preds):
        print(f"  Input: {xi}  |  Expected: {int(yi[0])}  |  Predicted: {pi[0]:.4f}  |  Rounded: {round(pi[0])}")
 
    print(f"\nFinal MSE Loss : {history[-1]:.6f}")