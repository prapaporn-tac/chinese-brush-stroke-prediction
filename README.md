# TCN Model Experiments

This directory contains the training code for Temporal Convolutional Network (TCN) architectures used in the Chinese Brush Stroke Thickness Prediction project.

## Model Architectures

Four TCN variants were implemented and evaluated:

| Model | Description |
|---|---|
| TCN-Attention | TCN enhanced with an attention mechanism |
| TCN-Multi-scale | TCN using multi-scale temporal feature extraction |
| TCN-WaveNet | TCN based on the WaveNet-style architecture |
| TCN-Residual | TCN incorporating residual connections |

## Objective

To investigate and compare different TCN architectures for predicting Chinese brush-stroke thickness from sequential data.

## Evaluation Metrics

Model performance was evaluated using:

- **MAE** – Mean Absolute Error
- **RMSE** – Root Mean Squared Error
- **DTW** – Dynamic Time Warping
- **SSIM** – Structural Similarity Index Measure

Evaluation was conducted on a held-out test set.

## Technologies

- Python
- TensorFlow / Keras
- Temporal Convolutional Network (TCN)

## Collaboration

This project was conducted collaboratively, with model implementation, training, and experimentation shared between team members.
