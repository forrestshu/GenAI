# Lab 2 Analysis

## 1. Probabilistic Differences Between a VAE and a Standard Autoencoder

A standard autoencoder maps an input image to a deterministic latent vector and then reconstructs the image from that vector. In contrast, a Variational Autoencoder (VAE) represents each input as a probability distribution in latent space, typically parameterized by a mean vector `mu` and a log-variance vector `logvar`. This means the latent representation is no longer a single point but a region with uncertainty.

The KL divergence term is a key difference. It regularizes the learned posterior distribution so that it stays close to a standard normal prior `N(0, I)`. Without this constraint, the latent space can become irregular, making random sampling unreliable. By aligning encoded samples with a known prior, the VAE learns a smoother and more structured latent manifold.

Because the latent space is trained to resemble `N(0, I)`, we can sample a new latent vector directly from that distribution and decode it into an image. This is why a VAE can generate novel faces that were not present in the training set. A standard autoencoder does not guarantee that randomly sampled latent vectors correspond to meaningful outputs.

## 2. Model Quality and Possible Improvements

Reconstructed and generated images from a vanilla VAE are usually globally coherent, but they often appear blurrier than images produced by GAN-based models. This happens because pixel-wise MSE encourages the model to average over plausible outputs, especially in high-variance regions such as hair, background details, and facial boundaries. Mild artifacts can also appear if the decoder capacity is limited or if the latent space is overly constrained.

The latent dimension size strongly affects the trade-off between compression and expressiveness. A very small latent dimension may remove important facial details and increase blur. A larger latent dimension can preserve more information, but if it is too large, the model may overfit or learn a less smooth latent space.

The KL weight `beta` also changes the balance between reconstruction fidelity and generative quality. A larger `beta` enforces stronger regularization, which often improves the continuity and sampleability of latent space but can worsen reconstruction sharpness. A smaller `beta` usually improves reconstruction quality, but if it becomes too small, the latent space may drift away from the Gaussian prior and reduce sampling quality.

Possible improvements include using `beta` scheduling, adding Batch Normalization, increasing decoder capacity, replacing MSE with a perceptual or BCE-style reconstruction objective where appropriate, and training for more epochs with careful monitoring of validation loss.
