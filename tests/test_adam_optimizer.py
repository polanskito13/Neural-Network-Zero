import numpy as np
from src.neural_engine import Layer_Dense, Optimizer_Adam

def test_adam_optimizer_update():
    """Verifica que Adam actualice los pesos y mantenga caches."""
    layer = Layer_Dense(2, 2)
    optimizer = Optimizer_Adam(learning_rate=0.1)
    
    # Simular gradientes
    layer.inputs = np.array([[1.0, 1.0]])
    layer.d_weights = np.ones((2, 2))
    layer.d_biases = np.ones((1, 2))
    
    weights_before = layer.weights.copy()
    optimizer.update_params(layer)
    optimizer.post_update_params()
    
    assert not np.array_equal(layer.weights, weights_before)
    assert hasattr(layer, 'weight_momentums')
    assert optimizer.iterations == 1
