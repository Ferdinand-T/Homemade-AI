import numpy as np
from sklearn.datasets import fetch_openml


def load_data():
    data = fetch_openml(name='mnist_784', version=1, as_frame=True)

    # scale 0-255 -> 0-1, keeps z = x@w from starting out huge
    x = data.data.to_numpy().astype(np.float64) / 255.0
    y = data.target.to_numpy().astype(int)  # labels come back as strings otherwise

    x_train, x_test = x[:60000], x[60000:]
    y_train, y_test = y[:60000], y[60000:]

    def one_hot(labels, num_classes=10):
        out = np.zeros((labels.shape[0], num_classes))
        out[np.arange(labels.shape[0]), labels] = 1
        return out

    return x_train, y_train, one_hot(y_train), x_test, y_test, one_hot(y_test)


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(z.dtype)  # 1 where z was positive, 0 otherwise


def softmax(z):
    # subtract row max first, just for numerical stability, doesn't change the result
    z_shifted = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def init_params(input_size, hidden_size, output_size, rng):
    # He init - random weights scaled by sqrt(2/fan_in), keeps things from
    # blowing up/dying out through relu. biases can just start at 0.
    w1 = rng.standard_normal((input_size, hidden_size)) * np.sqrt(2.0 / input_size)
    b1 = np.zeros(hidden_size)
    w2 = rng.standard_normal((hidden_size, output_size)) * np.sqrt(2.0 / hidden_size)
    b2 = np.zeros(output_size)
    return w1, b1, w2, b2


def forward(x, w1, b1, w2, b2):
    z1 = x @ w1 + b1
    a1 = relu(z1)
    z2 = a1 @ w2 + b2
    p = softmax(z2)
    return p, (x, z1, a1, z2, p)  # cache for backward()


def cross_entropy_loss(p, y_onehot):
    n = p.shape[0]
    p_clipped = np.clip(p, 1e-12, 1.0)  # avoid log(0)
    return -np.sum(y_onehot * np.log(p_clipped)) / n


def backward(cache, y_onehot, w2):
    x, z1, a1, z2, p = cache
    n = x.shape[0]

    # softmax + cross-entropy gradient simplifies to prediction - target
    dz2 = (p - y_onehot) / n
    dw2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)

    da1 = dz2 @ w2.T
    dz1 = da1 * relu_derivative(z1)  # kill gradient wherever relu was off
    dw1 = x.T @ dz1
    db1 = dz1.sum(axis=0)

    return dw1, db1, dw2, db2


def accuracy(p, y_labels):
    return np.mean(np.argmax(p, axis=1) == y_labels)


def train(x, y_onehot, y_labels, x_test, y_test, hidden_size=128,
          epochs=10, batch_size=128, lr=0.5, seed=0):
    n, input_size = x.shape
    output_size = y_onehot.shape[1]
    rng = np.random.default_rng(seed)
    w1, b1, w2, b2 = init_params(input_size, hidden_size, output_size, rng)

    for epoch in range(epochs):
        perm = rng.permutation(n)  # reshuffle so batches differ each epoch
        x_shuf, y_shuf = x[perm], y_onehot[perm]

        for start in range(0, n, batch_size):
            end = start + batch_size
            x_batch = x_shuf[start:end]
            y_batch = y_shuf[start:end]

            p_batch, cache = forward(x_batch, w1, b1, w2, b2)
            dw1, db1, dw2, db2 = backward(cache, y_batch, w2)

            w1 -= lr * dw1
            b1 -= lr * db1
            w2 -= lr * dw2
            b2 -= lr * db2

        p_train, _ = forward(x, w1, b1, w2, b2)
        p_test, _ = forward(x_test, w1, b1, w2, b2)
        loss = cross_entropy_loss(p_train, y_onehot)
        train_acc = accuracy(p_train, y_labels)
        test_acc = accuracy(p_test, y_test)

        print(f"epoch {epoch + 1}/{epochs}  loss {loss:.4f}  "
              f"train_acc {train_acc:.4f}  test_acc {test_acc:.4f}")

    return w1, b1, w2, b2


if __name__ == "__main__":
    x_train, y_train, y_train_oh, x_test, y_test, y_test_oh = load_data()
    train(x_train, y_train_oh, y_train, x_test, y_test)
