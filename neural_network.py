import numpy as np
import time

class NeuralNetwork(object):
    def __init__(self, topology: list[int], epochs: int = 400, learning_rate: float = 0.07, weight_scale: float = 1):
        # np.random.seed(67)

        self.topology = topology
        self.weights = []
        self.updated_weights = []
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.activations = []

        self._initialize_weights(weight_scale)
    
    def _initialize_weights(self, weight_scale):
        for idx in range(len(self.topology) - 1):
            num_rows = self.topology[idx]
            num_cols = self.topology[idx + 1]
            matrix = np.random.rand(num_rows, num_cols) * weight_scale
            self.weights.append(matrix)

    def forward(self, input):
        X = np.array(input)
        self.activations = []
        self.activations.append(X)
        
        for W in self.weights:
            X = self._sigmoid(np.dot(X, W))
            self.activations.append(X)

        return X

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x));

    def _sigmoid_derivative(self, x):
        return x * (1 - x)

    def train(self):
        onehots = np.eye(8, dtype=int)
        for _ in range(self.epochs):
            for oh in onehots:
                self._backpropagate(oh)

    def train_with_history(self):
        onehots = np.eye(8, dtype=int)
        mse_history = []

        for _ in range(self.epochs):
            total_loss = 0

            for oh in onehots:
                self._backpropagate(oh)
                y_pred = self.activations[-1]
                loss = self.calculate_loss(y_pred, oh)
                total_loss += loss

            avg_loss = total_loss / 8
            mse_history.append(avg_loss)

        return mse_history
    
    def _backpropagate(self, input_vector):
        y_pred = self.forward(input_vector)

        # For evaluation purposes
        # loss = self.calculate_loss(y_pred, input_vector)
        # print("MSE:", loss)

        error_term = y_pred - input_vector
        
        delta = error_term * self._sigmoid_derivative(self.activations[-1])

        self.updated_weights = [W.copy() for W in self.weights]

        for idx in reversed(list(range(len(self.weights)))):
            self.updated_weights[idx] -= self.learning_rate * np.outer(self.activations[idx], delta)
            
            if idx != 0:
                delta = np.dot(self.weights[idx], delta) * self._sigmoid_derivative(self.activations[idx])

        self.weights = self.updated_weights

    def calculate_loss(self, predicted, actual):
        n = predicted.shape[0]
        return (1/(2*n)) * np.sum((predicted - actual) ** 2)

    def predict (self, input_vector):
        result = np.argmax(self.forward(input_vector));
        print(result)

nn = NeuralNetwork([8, 3, 8])

# For evaluating performance
# start_time = time.time()

nn.train()
nn.predict([1, 0, 0, 0, 0, 0, 0, 0])

# For evaluating performance
# elapsed = time.time() - start_time
# print(f"Time taken for prediction: {elapsed:.6f} seconds")
