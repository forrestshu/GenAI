# DTS410TC Generative Artificial Intelligence

School of Artificial Intelligence and Advanced Computing  
Xi’an Jiaotong-Liverpool University

## Lab 2: Face Generation with Variational Autoencoder

## 1 Problem Statement

Participants will implement a Variational Autoencoder (VAE) to generate realistic face images based on the Align&Cropped version of the CelebA dataset. The goal is to understand probabilistic latent modelling, KL regularization, and generative sampling from the learned latent space.

## 2 Requirements

Participants should have access to a Python programming environment with Anaconda and should be familiar with PyTorch. A working knowledge of convolutional neural networks and loss functions is required for training deep learning models.

## 3 Instructions

### 3.1 Task 1: Data Preparation and Visualization

- Use the Align&Cropped version of the CelebA dataset.
- Resize all images to \(64 \times 64\) and normalize them to the \([0, 1]\) range.
- Create a PyTorch data loader for the training and validation split.
- Visualize one batch (e.g., 64 images in an \(8 \times 8\) grid) using matplotlib.

### 3.2 Task 2: VAE Architecture Design

- **Encoder**:
  - Consists of 4 convolutional layers with output channels \([32, 64, 128, 256]\), kernel size \(= 3\), stride \(= 2\), and padding \(= 1\).
  - Use ReLU activation after each layer.
  - The input size is \((3, 64, 64)\); the spatial resolution is halved at each layer:
    - \(64 \rightarrow 32 \rightarrow 16 \rightarrow 8 \rightarrow 4\)
  - The encoder output feature map is \((256, 4, 4)\), which is flattened to a vector of size \(256 \times 4 \times 4 = 4096\).
  - Two separate fully connected layers map this 4096-dimensional vector to:
    - \(\mu \in \mathbb{R}^{100}\), \(\log(\sigma^2) \in \mathbb{R}^{100}\).

- **Reparameterization Trick**:
  - Compute:
    \[
    \sigma = \exp\left(\frac{1}{2}\log(\sigma^2)\right).
    \]
  - Sample \(\epsilon \sim \mathcal{N}(0, I)\) and construct:
    \[
    z = \mu + \sigma \cdot \epsilon.
    \]

- **Decoder**:
  - A fully connected layer first expands the latent vector \(z \in \mathbb{R}^{100}\) to \(256 \times 4 \times 4\), then reshape to \((256, 4, 4)\).
  - The decoder uses 4 convolutional layers with bilinear upsampling between layers to gradually restore spatial resolution:
    - \(4 \rightarrow 8 \rightarrow 16 \rightarrow 32 \rightarrow 64\)
  - Use ReLU activation after each layer.
  - The final output layer uses a Sigmoid activation to ensure the output image lies in the \([0, 1]\) range.
  - Optionally, you may include Batch Normalization layers after each convolution for improved training stability.

### 3.3 Task 3: Training the VAE

- Use a loss function composed of two parts:
  - **Reconstruction Loss (MSE)** between input \(x\) and reconstructed image \(\hat{x}\):
    \[
    L_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^{N} \lVert x_i - \hat{x}_i \rVert^2
    \]
  - **KL Divergence Loss** (to match the posterior to a standard normal prior):
    \[
    L_{\text{KL}} = -\frac{1}{2}\sum_{j=1}^{d}\left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)
    \]
- Combine the two into the total loss:
  \[
  L = L_{\text{MSE}} + \beta \cdot L_{\text{KL}}
  \]
- Use the AdamW optimizer. Train the model for 20–30 epochs.
- Use a validation set to monitor overfitting and save the best model based on validation loss.
- Plot both training and validation loss curves for MSE and KL divergence.

### 3.4 Task 4: Image Generation

- After training, generate new face images by sampling latent vectors:
  \[
  z \sim \mathcal{N}(0, I)
  \]
  and passing them through the decoder.
- Visualize generated samples in a grid.

### 3.5 Task 5: Latent Space Interpolation

- Select two latent vectors \(z_1\) and \(z_2\) (e.g., obtained by encoding two images or sampled from the prior).
- Linearly interpolate between them:
  \[
  z_{\text{interp}} = (1 - \alpha)z_1 + \alpha z_2,\quad \alpha \in [0, 1].
  \]
- Generate and visualize the sequence of images (e.g., 10 steps) to demonstrate smooth transitions in facial attributes.

### 3.6 Task 6: Analysis

1. **Probabilistic Differences**: Explain how a VAE differs from a standard autoencoder. Include:
   - The use of probability distributions in the latent space.
   - The role of KL divergence in enforcing a prior.
   - Why a VAE can generate novel images by sampling \(z \sim \mathcal{N}(0, I)\).
2. **Model Quality and Improvements**: Reflect on the quality of reconstructed and generated images. Discuss:
   - Visual quality issues (e.g., blurriness or artifacts).
   - The impact of the latent dimension size and the KL weight \(\beta\).

