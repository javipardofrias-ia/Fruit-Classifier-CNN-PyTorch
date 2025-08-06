
# Fruit-Classifier-CNN-PyTorch — CNN for Fruit & Vegetable Classification

## 📘 Description

This project implements and trains a Convolutional Neural Network (CNN) using the `PyTorch` library to classify images from the `fruits-360` dataset. The goal is to build a robust image classification model capable of distinguishing between a wide variety of fruits and vegetables. The notebook provides a comprehensive guide through the entire machine learning pipeline for an image classification task.

The project demonstrates key concepts such as data preprocessing, stratified splitting for balanced datasets, defining a multi-layered CNN architecture, and analyzing model performance by plotting loss and accuracy curves.

## 🛠️ Requirements

Ensure you have Python 3.8+ and the following libraries installed:

```bash
pip install torch pandas matplotlib scikit-learn torchvision kagglehub
```

Libraries used:

  * `torch`, `torch.nn`, `torch.optim` – The core PyTorch components for building and training the neural network.
  * `torchvision` – For data transformations and loading the image dataset.
  * `pandas` – For data manipulation and saving the final predictions to a CSV file.
  * `matplotlib.pyplot` – For plotting the training and validation curves.
  * `sklearn.model_selection.StratifiedShuffleSplit` – For creating a balanced split of the dataset.
  * `kagglehub` – To easily download the `fruits-360` dataset.

## 📊 Data Preprocessing

Preprocessing is a critical step to prepare the image data for the CNN. This project follows these steps:

1.  **Data Loading**: The `fruits-360` dataset is downloaded from Kaggle Hub and loaded using `torchvision.datasets.ImageFolder`, which automatically organizes images by class.
2.  **Transformations**: A `transforms.Compose` pipeline is used to:
      * **Resize**: All images are resized to a uniform `100x100` pixels. This ensures all inputs to the CNN have a consistent size.
      * **Convert to Tensor**: The images are converted into PyTorch tensors. This step also scales the pixel values from their original range of `[0, 255]` to `[0, 1]`, which is a common practice for neural networks to speed up convergence and prevent saturation of activation functions.
3.  **Data Splitting**: A stratified split is performed on the training dataset using `StratifiedShuffleSplit`. This approach guarantees that the proportion of each class is maintained in both the training (80%) and validation (20%) sets, which is crucial for a dataset with a large number of classes to prevent imbalance.

## 🧠 AI Model Structure

The neural network is a Convolutional Neural Network (`RedConvolucionalFrutas`) designed to process image data. The structure is implemented as a `torch.nn.Sequential` model:

  * **Convolutional Blocks**: The model has three convolutional layers (`Conv2d`) with increasing depth (16, 32, and 64 filters). Each convolutional layer is followed by a `ReLU` activation function to introduce non-linearity and a `MaxPool2d` layer to downsample the feature maps, which reduces computational complexity and helps the model learn more robust features.
  * **Flattening**: After the convolutional layers, a `Flatten` layer converts the 3D feature maps into a 1D vector.
  * **Fully Connected Layers**: The flattened features are passed to a fully connected network. The first linear layer maps the features to a hidden layer of 256 neurons with a `ReLU` activation. A `Dropout(0.5)` layer is then applied to randomly "drop out" half of the neurons, which is a regularization technique to prevent overfitting.
  * **Output Layer**: The final `Linear` layer maps the 256-neuron hidden layer to the number of output classes, providing a score for each fruit or vegetable. This output is then fed into a `CrossEntropyLoss` function for multi-class classification.

## 🧬 Training and Results

The training process is executed with different learning rates and includes an early stopping mechanism.

  * **Training Loop**: The model is trained for a maximum of 7 epochs. It uses the `RMSprop` optimizer and `nn.CrossEntropyLoss`.
  * **Early Stopping**: The training stops prematurely if the training loss drops below a threshold of `0.2`, indicating sufficient model convergence.
  * **Performance Metrics**: The training and validation loss and accuracy are tracked at each epoch. These values are used to generate plots that visualize the model's learning process.
  * **Analysis of Results**: The project analyzes the model's output on the test set, identifying common misclassifications (e.g., between different types of apples or tomatoes) and suggesting that these confusions are due to subtle visual similarities.
  * **Final Output**: The best-performing model (based on validation loss) is saved, and a CSV file (`predicciones_top3.csv`) is generated with the top three predictions and their probabilities for each test image.

## 🚀 How to Run

1.  Download or clone the repository.
2.  Open the notebook:
    ```bash
    jupyter notebook L3P1_FandV.ipynb
    ```
3.  Run the cells sequentially to:
      * Set up the environment and download the dataset.
      * Define the data loaders, model architecture, and training functions.
      * Train the model with different learning rates.
      * Visualize the training performance.
      * Generate and save the final predictions.
