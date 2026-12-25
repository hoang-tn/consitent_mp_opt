# Project overview
This project trains a neural network to solve multi-period QP and SOCP problems. The model must:
- Handle varying number of periods. Be scalable with the number of variables.
- This method is using self-supervised learning, that does not use any labels.
- Use the self consistency by sampling chunk of the horizon to improve the generalization to longer horizon.

# Requirements
- Use the `miqp` conda environment. 
- Stack: JAX, Flax NNX, Optax, Grain.

