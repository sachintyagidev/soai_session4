# SOAI Session 4 - MNIST Classification with Convolutional Neural Network

## Overview
This project implements a Convolutional Neural Network (CNN) for digit classification on the MNIST dataset using PyTorch. The implementation demonstrates a simple yet effective approach to image classification with data augmentation and proper training procedures.

## Dataset
- **Dataset**: MNIST (Modified National Institute of Standards and Technology)
- **Task**: Handwritten digit classification (0-9)
- **Image Size**: 28x28 pixels (grayscale)
- **Training Samples**: 60,000
- **Test Samples**: 10,000
- **Classes**: 10 (digits 0-9)

### Data Preprocessing
- **Normalization**: Mean=0.1307, Std=0.3081 (MNIST-specific values)
- **Data Augmentation** (Training only):
  - Random rotation (±10 degrees)
  - Resize to 28x28 pixels
- **Data Format**: Converted to PyTorch tensors with shape [1, 28, 28]

## Neural Network Architecture

### Model: SimpleMNIST
The model implements a lightweight CNN architecture optimized for MNIST classification:

```
Input: [Batch Size, 1, 28, 28]
    ↓
Conv2d(1 → 8, kernel=3, stride=1, padding=1) + ReLU
    ↓
MaxPool2d(kernel=2, stride=2)  # 28×28 → 14×14
    ↓
Conv2d(8 → 12, kernel=3, stride=1, padding=1) + ReLU
    ↓
MaxPool2d(kernel=2, stride=2)  # 14×14 → 7×7
    ↓
Flatten: [Batch Size, 12×7×7 = 588]
    ↓
Linear(588 → 32) + ReLU
    ↓
Linear(32 → 10)  # 10 output classes
    ↓
Output: [Batch Size, 10]
```

### Architecture Details
- **Convolutional Layers**: 2 layers
  - Conv1: 1 input channel → 8 filters, 3×3 kernel
  - Conv2: 8 input channels → 12 filters, 3×3 kernel
- **Pooling**: MaxPool2d with 2×2 kernel after each conv layer
- **Fully Connected Layers**: 2 layers
  - FC1: 588 → 32 neurons with ReLU activation
  - FC2: 32 → 10 neurons (output layer, no activation)
- **Total Parameters**: 20,134 trainable parameters
- **Activation Function**: ReLU (Rectified Linear Unit)

## Training Configuration

### Hyperparameters
- **Optimizer**: SGD (Stochastic Gradient Descent)
  - Learning Rate: 0.05
  - Momentum: 0.9
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 512
- **Epochs**: 1 (for demonstration)
- **Device**: CUDA (GPU acceleration when available)

### Training Process
- **Data Loading**: 
  - 2 workers for parallel data loading
  - Pin memory enabled for faster GPU transfer
  - Shuffling disabled for reproducible results
- **Training Loop**:
  - Forward pass through the network
  - Loss calculation using CrossEntropyLoss
  - Backpropagation and parameter updates
  - Real-time accuracy and loss monitoring

## Performance Results

### Training Results (1 Epoch)
- **Final Training Accuracy**: 75.38%
- **Final Training Loss**: 0.3537
- **Test Accuracy**: 96.78% (9,678/10,000 correct predictions)
- **Test Loss**: 0.1003

### Model Characteristics
- **Parameter Efficiency**: Only 20,134 parameters for 96.78% accuracy
- **Fast Training**: Single epoch achieves high test accuracy
- **Lightweight**: Suitable for deployment on resource-constrained devices

## Implementation Features

### Code Structure
1. **Data Loading**: MNIST dataset with custom transforms
2. **Model Definition**: SimpleMNIST class inheriting from nn.Module
3. **Training Functions**: Modular train() and test() functions
4. **Progress Tracking**: Real-time progress bars and accuracy monitoring
5. **Error Analysis**: Framework for collecting misclassified samples

### Key Functions
- `GetCorrectPredCount()`: Calculates number of correct predictions
- `count_params()`: Counts trainable parameters in the model
- `train()`: Training loop with progress tracking
- `test()`: Evaluation loop with loss and accuracy calculation

## Dependencies
- PyTorch
- Torchvision
- Matplotlib (for visualization)
- tqdm (for progress bars)
- Collections (for data analysis)

## Usage
1. Ensure CUDA is available for GPU acceleration
2. Run the notebook cells sequentially
3. The model will automatically download MNIST data if not present
4. Training and testing will execute automatically
5. Results are displayed in real-time with progress bars

## Model Insights
- The architecture demonstrates that even simple CNNs can achieve high accuracy on MNIST
- The two-convolutional-layer design with max pooling effectively extracts spatial features
- The small number of parameters (20K) makes the model efficient and fast to train
- Single epoch training shows the model's ability to quickly learn digit patterns

## Future Enhancements
- Increase number of epochs for better training
- Implement learning rate scheduling
- Add more data augmentation techniques
- Experiment with different architectures (ResNet, DenseNet)
- Implement early stopping and model checkpointing
- Add confusion matrix and detailed error analysis
