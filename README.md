# MRI & X-ray Classification Using RNN

## Project Overview
This project is a Deep Learning application developed using Python and Recurrent Neural Networks (RNN). It uses a trained neural network model to classify uploaded medical images into four output classes.

The project provides a simple interactive interface using Streamlit.

## Objectives
- Explore deep learning for medical image classification.
- Develop an RNN-based classification model.
- Process and prepare images for model prediction.
- Provide an interactive prediction interface.

## Technologies Used
- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Matplotlib

## Model Architecture
The project uses a Sequential neural network containing:

- Input layer
- SimpleRNN layer (128 units)
- Dropout layer (0.3)
- SimpleRNN layer (64 units)
- Dropout layer (0.3)
- Dense layer (64 units, ReLU activation)
- Dropout layer (0.3)
- Output layer (4 units, Softmax activation)

## Image Preprocessing
The application performs the following preprocessing steps:

1. Loads the input image
