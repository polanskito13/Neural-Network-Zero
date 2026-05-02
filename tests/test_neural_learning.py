import pytest
import numpy as np
from src.neural_engine import Layer_Dense, Activation_ReLU, Activation_Softmax_Loss_Entropy, Optimizer_Adam

def test_learning_step():
    """Verifica que un paso de entrenamiento con Adam reduzca la perdida."""
    X = np.array([[0.1, 0.2], [0.3, 0.4]])
    y = np.array([0, 1])

    dense = Layer_Dense(2, 3)
    relu = Activation_ReLU()
    loss_activation = Activation_Softmax_Loss_Entropy()
    optimizer = Optimizer_Adam(learning_rate=0.05)

    # 1. Forward inicial
    out1 = dense.forward(X)
    act1 = relu.forward(out1)
    loss_initial = loss_activation.forward(act1, y)

    # 2. Backward
    dloss = loss_activation.backward(loss_activation.output, y)
    drelu = relu.backward(dloss)
    dense.backward(drelu)

    # 3. Update
    optimizer.pre_update_params()
    optimizer.update_params(dense)
    optimizer.post_update_params()

    # 4. Segundo Forward
    out1_new = dense.forward(X)
    act1_new = relu.forward(out1_new)
    loss_final = loss_activation.forward(act1_new, y)

    assert loss_final < loss_initial
    print(f"\nLoss Initial: {loss_initial:.4f} | Loss Final: {loss_final:.4f}")
