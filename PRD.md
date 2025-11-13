# Product Requirements Document: Interactive Mathematical Function Visualizer

## 1. Introduction

This document outlines the product requirements for the Interactive Mathematical Function Visualizer. The project is a suite of Python scripts designed to provide interactive visualizations of common mathematical and statistical functions. The goal is to help users build intuition and understand how various parameters affect the behavior of these functions.

## 2. Target Audience

*   **Students**: Learning concepts in statistics, machine learning, and mathematics.
*   **Data Scientists & ML Engineers**: Exploring function behaviors and for educational/demonstration purposes.
*   **Developers**: Anyone interested in interactive plotting with Python.

## 3. Features

The visualizer includes the following interactive scripts:

*   **F2: Interactive 2D Sigmoid Plot**: A 2D plot of the generalized sigmoid function with interactive sliders.
*   **F3: Interactive 3D Logistic Regression Visualization**: A 3D plot that visualizes the relationship between parameters in a logistic regression model.

## 4. Functional Requirements


### F2: Interactive 2D Sigmoid Plot (`interactive_sigmoid.py`)
*   **FR2.1**: The script must display a 2D plot of the generalized sigmoid function `s(z) = 1 / (1 + e^-(beta0 + beta1*z))`.
*   **FR2.2**: The UI must include interactive sliders to control the `beta0` (shift) and `beta1` (steepness) parameters.
*   **FR2.3**: The plot must update in real-time as the user adjusts the sliders.
*   **FR2.4**: The plot title should dynamically update to show the current function with the selected parameter values.

### F3: Interactive 3D Logistic Regression Visualization (`interactive_logistic_3d.py`)
*   **FR3.1**: The script must display an interactive 3D plot.
*   **FR3.2**: The plot axes will represent `beta0`, `beta1`, and probability `p`.
*   **FR3.3**: The script will render a 3D surface representing the relationship between `beta0`, `beta1`, and `p` for a given value of `x`.
*   **FR3.4**: The UI must include a slider to control the input variable `x`.
*   **FR3.5**: The UI must include sliders for `beta0` and `beta1` that control a highlighted point on the surface.
*   **FR3.6**: The 3D plot must update in real-time as sliders are adjusted.

## 5. Technical Requirements

*   **TR1**: The project must be written in Python 3.
*   **TR2**: It must use the `numpy` library for numerical operations.
*   **TR3**: It must use the `matplotlib` library for plotting and UI widgets.
*   **TR4**: Dependencies must be listed in a `requirements.txt` file.

## 6. Future Enhancements

*   Add support for more activation functions (e.g., ReLU, Tanh, Leaky ReLU).
*   Implement visualizations for other statistical concepts (e.g., probability distributions, gradient descent).
*   Package the project for easy installation via `pip`.
*   Develop a more unified GUI application (e.g., using PyQt or Tkinter) that houses all visualizations in one window.
