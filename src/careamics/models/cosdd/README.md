# COSDD autoregressive and signal decoders

`PixelCNN` models the noise as a Gaussian mixture conditioned on a latent signal
code. Causal convolutions run along one spatial axis (`x`, `y`, or `z`);
`noise_direction="none"` treats pixels as independent given the signal code.
`SDecoder` maps the signal code to image space.

These modules are adapted from
[krulllab/COSDD](https://github.com/krulllab/COSDD)
(`models/pixelcnn.py`, `models/s_decoder.py`, `models/nn.py`, `models/utils.py`),
MIT License, Copyright (c) 2023 krulllab. Each source file keeps that
attribution in its module docstring.

Reference: Salmon, B. and Krull, A., 2025. "Unsupervised Denoising for
Signal-Dependent and Row-Correlated Imaging Noise". Proceedings of the Winter
Conference on Applications of Computer Vision (WACV), pp. 2379-2389.
<https://doi.org/10.48550/arXiv.2310.07887>

The COSDD Ladder VAE is the CAREamics LVAE and is not part of this folder.
