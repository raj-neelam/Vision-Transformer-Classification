# Vision Transformers and CNNs for Image Classification

This repository explores and compares the performance of two popular deep learning architectures—**Vision Transformers (ViT)** and **Convolutional Neural Networks (CNN)**—on image classification tasks using the CIFAR-10 and CIFAR-100 datasets. All implementations are done from scratch or customized using PyTorch.

## Project Structure

The workspaces contains separate Jupyter Notebooks for each model and dataset combination to keep the implementations clear and self-contained:

*   **`Vision-transformer.ipynb`**: Implementation of the Vision Transformer (ViT) architecture applied to the CIFAR-10 dataset.
*   **`Vision-transformer-Cifar100.ipynb`**: Implementation of the Vision Transformer (ViT) architecture applied to the more challenging CIFAR-100 dataset.
*   **`Vision-CNN.ipynb`**: Implementation of a baseline Convolutional Neural Network (CNN) for the CIFAR-10 dataset.
*   **`Vision-CNN-Cifar100.ipynb`**: Implementation of a baseline Convolutional Neural Network (CNN) for the CIFAR-100 dataset.

### Directories
*   **`Models/`**: Directory where trained model checkpoints and weights (`.pth` or `.pt` files) are saved during and after training.
*   **`runs/`**: Directory used for storing TensorBoard log files. You can visualize training progress (loss, accuracy, etc.) by pointing TensorBoard to this directory.
*   **`data/`**: Directory where the CIFAR-10 and CIFAR-100 datasets are automatically downloaded and stored by the `torchvision` dataset loaders.

## Key Features

*   **Custom Architectures**: Explore how ViT patches images and processes them using self-attention mechanisms compared to the local feature extraction of CNNs.
*   **Data Augmentation**: Standard data augmentations (like random cropping, horizontal flipping, etc.) are implemented using `torchvision.transforms` to improve model generalization.
*   **Evaluation & Metrics**: Model performance is evaluated using standard metrics. Confusion matrices are plotted using `seaborn` and `scikit-learn` to visualize classification results in detail.
*   **Experiment Tracking**: Training metrics are recorded using `torch.utils.tensorboard.SummaryWriter` to easily monitor loss and accuracy curves over epochs.

## Requirements

To run the notebooks in this project, you need a Python environment with the following libraries installed:

*   `torch` (PyTorch)
*   `torchvision`
*   `matplotlib`
*   `numpy`
*   `scikit-learn`
*   `seaborn`
*   `tqdm`
*   `tensorboard`

You can install these dependencies using pip:
```bash
pip install torch torchvision matplotlib numpy scikit-learn seaborn tqdm tensorboard
```

*(Note: It is highly recommended to install the CUDA-enabled version of PyTorch to accelerate training on an NVIDIA GPU.)*

## Usage

1.  **Clone the repository** (if applicable).
2.  **Install the required dependencies** in your Python environment.
3.  **Start Jupyter Notebook** or open the notebooks in your preferred IDE (like VS Code or JupyterLab):
    ```bash
    jupyter notebook
    ```
4.  **Run the notebooks**: Open any of the provided `.ipynb` files and run the cells sequentially. The notebooks are designed to automatically download the necessary dataset into the `data/` folder, define the models, run the training loops, and evaluate the final model.
5.  **Monitor Training**: To view the training logs, open a new terminal in the project directory and start TensorBoard:
    ```bash
    tensorboard --logdir=runs
    ```
    Then, open the provided URL (usually `http://localhost:6006`) in your browser.
