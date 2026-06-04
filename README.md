# Traffic Sign Classification using AlexNet

## Overview

This project applies deep learning and transfer learning techniques to classify traffic signs from the German Traffic Sign Recognition Benchmark (GTSRB) dataset. Instead of classifying all 43 original traffic sign classes, the dataset was simplified into three main categories:

- Circle
- Triangle
- BlueSign

The goal of this project was to demonstrate how a pre-trained convolutional neural network, AlexNet, can be adapted for a custom image classification task using MATLAB.

## Project Purpose

Traffic sign recognition is an important computer vision problem used in areas such as autonomous driving, driver assistance systems, and intelligent transportation systems. This project focuses on simplifying the classification problem by grouping related traffic signs into broader visual categories, making the task easier to train and evaluate while still demonstrating the effectiveness of transfer learning.

## Dataset

The project uses images from the German Traffic Sign Recognition Benchmark (GTSRB). The original dataset contains multiple traffic sign classes, but this project filters and relabels selected classes into three new categories.

Excluded classes were removed from the dataset before training. The remaining images were copied into newly organized category folders so they could be loaded using MATLAB’s `imageDatastore`.

## Technologies Used

- MATLAB
- Deep Learning Toolbox
- AlexNet
- GTSRB Dataset
- imageDatastore
- Data Augmentation
- Confusion Matrix Evaluation

## Methodology

The project follows these main steps:

1. Load the GTSRB metadata from `Train.csv`
2. Filter out excluded traffic sign classes
3. Relabel selected ClassIDs into Circle, Triangle, or BlueSign
4. Copy images into new category folders
5. Load the organized dataset using `imageDatastore`
6. Split the data into training and testing sets
7. Apply image augmentation to improve generalization
8. Modify the final layers of AlexNet for 3-class classification
9. Train the model using stochastic gradient descent with momentum
10. Evaluate the model using accuracy and a confusion matrix

## Model Details

The project uses a pre-trained AlexNet model and modifies its final classification layers to support three output classes. The model was trained using the following settings:

- Optimizer: SGDM
- Mini-batch size: 64
- Epochs: 6
- Initial learning rate: 1e-4
- Training/testing split: 80/20
- Data augmentation:
  - Random X reflection
  - Random X translation
  - Random Y translation

## Results

The trained model achieved strong classification performance, reaching validation accuracy between approximately 98.78% and 100%. The confusion matrix showed that the model correctly classified the test images across the three categories with very few or no misclassifications.

These results show that transfer learning can be highly effective for image classification tasks, even when working with a simplified version of a larger dataset.

## Key Takeaways

This project helped demonstrate the value of transfer learning for computer vision tasks. By using a pre-trained AlexNet model, the project was able to achieve high accuracy without needing to train a deep neural network from scratch.

Important lessons from this project include:

- How to preprocess and organize image datasets
- How to relabel classes for a custom classification task
- How to use MATLAB’s `imageDatastore`
- How data augmentation improves model robustness
- How to modify a pre-trained CNN for a new classification problem
- How to evaluate model performance using accuracy and a confusion matrix

## Future Improvements

Possible future improvements include:

- Classifying all 43 original GTSRB traffic sign classes
- Comparing AlexNet with other CNN architectures such as ResNet50 or GoogLeNet
- Testing additional augmentation techniques
- Improving dataset balance across categories
- Deploying the trained model in a simple user interface

## Author

Joshua Smith
