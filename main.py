import numpy as np
import matplotlib.pyplot as plt
from src.neural_engine import Layer_Dense, Activation_ReLU, Activation_Softmax_Loss_Entropy, Optimizer_Adam

def create_data(samples, classes):
    X = np.zeros((samples*classes, 2))
    y = np.zeros(samples*classes, dtype='uint8')
    for j in range(classes):
        ix = range(samples*j, samples*(j+1))
        r = np.linspace(0.0, 1, samples)
        t = np.linspace(j*4, (j+1)*4, samples) + np.random.randn(samples)*0.2
        X[ix] = np.c_[r*np.sin(t), r*np.cos(t)]
        y[ix] = j
    return X, y

# 1. Preparar datos y red
X, y = create_data(100, 3)
dense1 = Layer_Dense(2, 64)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(64, 3)
loss_activation = Activation_Softmax_Loss_Entropy()
optimizer = Optimizer_Adam(learning_rate=0.05, decay=5e-7)

# 2. Bucle de entrenamiento
print("Entrenando Red Neuronal Profunda...")
for epoch in range(1001):
    # Forward pass
    out1 = dense1.forward(X)
    act1 = activation1.forward(out1)
    out2 = dense2.forward(act1)
    loss = loss_activation.forward(out2, y)

    # Calcular precision
    predictions = np.argmax(loss_activation.output, axis=1)
    accuracy = np.mean(predictions == y)

    if not epoch % 100:
        print(f'Epoch: {epoch}, Acc: {accuracy:.3f}, Loss: {loss:.3f}, LR: {optimizer.current_learning_rate:.5f}')

    # Backward pass
    dloss = loss_activation.backward(loss_activation.output, y)
    ddense2 = dense2.backward(dloss)
    dact1 = activation1.backward(ddense2)
    dense1.backward(dact1)

    # Optimizacion
    optimizer.pre_update_params()
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    optimizer.post_update_params()

print("\nEntrenamiento completado. Generando grafica...")
plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral)
plt.title("Dataset Spiral: Clasificacion Exitosa")
plt.savefig("decision_boundary.png")
