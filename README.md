# Neural Network From Scratch
High-performance Deep Learning framework built entirely in NumPy. This project implements a modular multi-layer perceptron (MLP) capable of solving complex non-linear classification problems through manual backpropagation.

## Technical Features
- **Modular Design:** Independent components for Layers (Dense), Activation Functions (ReLU, Softmax), and Loss (Categorical Cross-Entropy).
- **Adam Optimizer:** Full manual implementation including Momentum, RMSProp, Bias Correction, and Learning Rate Decay.
- **Weight Initialization:** He Initialization (Kaiming) for deep gradient stability and faster convergence.
- **Mathematical Rigor:** Analytical derivatives and vectorised operations for the entire training loop.

## Performance Analysis: Spiral Dataset
The engine achieves over 99% accuracy on the non-linear Spiral dataset, demonstrating robust convergence and decision boundary definition.

![Decision Boundary](decision_boundary.png)

### Training Metrics


| Epoch | Accuracy | Loss | Learning Rate |
|-------|----------|------|---------------|
| 0     | 0.333    | 1.203| 0.0500        |
| 100   | 0.993    | 0.040| 0.0500        |
| 1000  | 0.993    | 0.012| 0.0499        |

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Execute training and visualization
python main.py

# Run unit tests
python -m pytest
```

## Repository Structure
- `src/neural_engine.py`: Core implementation of layers, activations, and optimizers.
- `tests/`: Scientific validation of learning steps and gradient updates.
- `main.py`: Experimental script for model training and visualization.

## Author
Developed by polanskito13 - AI Engineering Portfolio.
