# Consistent Multi-Period Optimization

This project uses JAX, Flax NNX, Optax, and Grain to train neural networks for
self-supervised multi-period QP and SOCP solving. It supports variable horizons
and uses sampled-horizon consistency training to improve generalization.

## Setup

Use the `miqp` Conda environment:

```bash
conda activate miqp
pip install -r requirements.txt
```

Gurobi 13.0.2 is needed only to generate labeled datasets:

```bash
module load gurobi/13.0.2
```

## Generate datasets

Generate the default QP and SOCP train, validation, and test splits:

```bash
bash scripts/data_generation/generate.sh
```

Generate one split manually:

```bash
python -m datagen.generate problem=multiperiod/tiny_qp split=train num=50000
python -m datagen.generate problem=multiperiod/tiny_qp split=val num=500
python -m datagen.generate problem=multiperiod/tiny_qp split=test num=500
```

## Train

```bash
bash scripts/training/train.sh
```

Select a problem or override Hydra options:

```bash
bash scripts/training/train.sh FAMILY=multiperiod VARIANT=tiny_qp
python -m training.train data.dataset=multiperiod/tiny_socp/data_train.h5 optim.steps=10000
```

## Test

```bash
python -m training.test
```

## Run tests

```bash
pytest -q
```
