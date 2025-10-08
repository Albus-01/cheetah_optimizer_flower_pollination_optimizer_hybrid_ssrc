# Hybrid Optimizer for SSRC Dataset Classification

This project applies a hybrid metaheuristic algorithm (FPA-COA) to train a neural network for a classification task on the Social Science Research Council (SSRC) dataset.

## Project Structure

- `main.py`: The main script to execute the full data processing and optimization pipeline.
- `model_architecture.py`: Defines the PyTorch neural network for the SSRC classification task.
- `preprocessing_and_model_training.py`: Contains functions to load, clean, encode, and balance the `SSRC.csv` data.
- `smo_optimizer.py`: The implementation of the hybrid FPA-COA algorithm used to optimize the model's weights.
- `SSRC.csv`: The dataset file (you must provide this).

## Requirements

The project requires the following Python libraries:
- `torch`
- `pandas`
- `scikit-learn`
- `imblearn` (for SMOTE)
- `numpy`
- `scipy`

You can install them using pip:
```bash
pip install torch pandas scikit-learn imbalanced-learn numpy scipy