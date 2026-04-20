# Style Transfer GAN Project

A comprehensive implementation of neural style transfer and image-to-image translation using Generative Adversarial Networks (GANs). This project demonstrates two main approaches: classical neural style transfer and modern StarGAN v2 for facial attribute manipulation.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Project Components](#project-components)
- [Results](#results)
- [Contributing](#contributing)
- [References](#references)

## Overview

This project explores two powerful techniques for artistic style transfer and face synthesis:

1. **Neural Style Transfer**: An optimization-based approach that blends content and style images to create artistic renderings of photographs
2. **StarGAN v2**: A state-of-the-art unsupervised image-to-image translation model for facial attribute synthesis

The project includes implementations, pre-trained models, extensive datasets of art styles and celebrity faces, and detailed analysis of results.

## Description

This comprehensive project demonstrates the practical application of deep learning and GANs for image manipulation and transformation. The project serves as both an educational resource and a functional toolkit for understanding and implementing modern computer vision techniques.

### What This Project Does

**Neural Style Transfer** transforms ordinary photographs into artistic masterpieces by applying the visual style of famous artworks. By leveraging convolutional neural networks (CNNs), the system analyzes the texture, color palette, and brushwork of reference art styles and applies them to content images while preserving the original subject matter and composition.

**StarGAN v2 Face Synthesis** takes facial attribute transfer to the next level by performing unsupervised image-to-image translation. It learns the underlying structure of facial variations across different domains (gender, ethnicity, age-related features, etc.) and can seamlessly transform faces while maintaining the individual's identity and unique characteristics.

### Why This Matters

- **Artistic Expression**: Automatically convert personal photos into artwork in various famous styles
- **Creative Applications**: Useful for digital art, entertainment, social media filters, and creative content generation
- **Research Value**: Demonstrates how neural networks understand and manipulate visual features
- **Diverse Representation**: Analyzes how factors like skin tone and facial structure affect style transfer quality, highlighting potential biases in AI models
- **Facial Attribute Manipulation**: Enables research in facial recognition, biometric analysis, and understanding facial feature importance

### Key Insights

This project provides valuable analysis on:
- How different artistic styles interact with different facial features and skin tones
- The impact of training data composition on model performance
- Feature preservation capabilities of modern GANs during image translation
- The relationship between visual similarity and style transfer quality

## ✨ Features

- **Neural Style Transfer Implementation**
  - Content and style loss optimization
  - Support for 10+ artistic styles
  - Grayscale and color style transfer
  - Analysis of style transfer quality across different faces

- **StarGAN v2 Face Synthesis**
  - Unsupervised facial attribute manipulation
  - Gender and domain translation
  - Feature preservation (identity, pose, tattoos, etc.)
  - High-resolution output generation

- **Comprehensive Datasets**
  - 10 art styles (Classicism, Cubism, Surrealism, etc.)
  - Celebrity face collections with diverse features
  - CelebA-HQ dataset integration for StarGAN v2

- **Pre-trained Models**
  - Style transfer GAN weights (`style_transfer_gan.pth`)
  - StarGAN v2 pre-trained models

## 📁 Project Structure

```
GAN/
├── README.md                                    # This file
├── T1.ipynb                                     # Main implementation notebook
├── style_transfer_gan.pth                       # Pre-trained model weights
├── styled_output.jpg                            # Example output
│
├── Style-Transfer-GAN/                          # Detailed project documentation
│   ├── README.md                                # Project-specific documentation
│   ├── style_transfer_gan.ipynb                 # Neural style transfer implementation
│   ├── style_transfer_gan_2.ipynb               # Extended style transfer examples
│   ├── StarGAN_v2_celeb_face_synthesizer.ipynb  # StarGAN v2 implementation
│   │
│   ├── art-styles/                              # Artistic style reference images
│   │   ├── classicism/
│   │   ├── contemporary/
│   │   ├── cubism/
│   │   ├── expressionism/
│   │   ├── fauvism/
│   │   ├── modern art/
│   │   ├── pop art/
│   │   ├── renaissance/
│   │   ├── romanticism/
│   │   └── surrealism/
│   │
│   ├── celebrity-faces/                         # Source images for synthesis
│   │   ├── female/                              # Female celebrity faces
│   │   └── male/                                # Male celebrity faces
│   │
│   ├── lady gaga face results/                  # Generated results
│   ├── the weeknd face results/
│   ├── wesley snipes face results/
│   │
│   ├── stargan-result/                          # StarGAN v2 outputs
│   ├── stargan-v2/                              # StarGAN v2 model files
│   ├── losses/                                  # Training loss logs
│   └── ...
```

## Installation

### Prerequisites
- Python 3.7+
- PyTorch 1.6+
- Jupyter Notebook
- CUDA-capable GPU (recommended)

### Setup

1. Clone or download this repository:
```bash
git clone <repository-url>
cd GAN
```

2. Install required dependencies:
```bash
pip install torch torchvision
pip install jupyter numpy pillow matplotlib scipy
```

3. For StarGAN v2, install additional dependencies:
```bash
pip install torch-fidelity
```

## Usage

### Running Neural Style Transfer

1. Open the main Jupyter notebook:
```bash
jupyter notebook Style-Transfer-GAN/style_transfer_gan.ipynb
```

2. The notebook includes:
   - Style transfer implementation and explanations
   - Tutorial on how the technique works
   - Code to reproduce the results with provided art styles and celebrity faces

### Running StarGAN v2 Face Synthesis

1. Open the StarGAN notebook:
```bash
jupyter notebook Style-Transfer-GAN/StarGAN_v2_celeb_face_synthesizer.ipynb
```

2. Features:
   - Face synthesis across different genders
   - Attribute manipulation while preserving identity
   - Batch processing of multiple source images
   - Reference-based style transfer to CelebA-HQ dataset

### Quick Start with T1.ipynb

Run the main notebook for a quick demonstration:
```bash
jupyter notebook T1.ipynb
```

## Project Components

### Neural Style Transfer

This approach uses a pre-trained VGG network to extract content and style features:

- **Content Loss**: Ensures the output maintains the structure of the content image
- **Style Loss**: Applies the artistic style from reference images
- **Total Variation Loss**: Reduces noise in the output

The implementation is tested on three celebrity faces with varying skin tones and facial structures to analyze model performance.

### StarGAN v2 Face Synthesis

A state-of-the-art unsupervised image translation model that:

- Learns mappings between different image domains
- Preserves identity-specific features
- Supports gender translation (male ↔ female)
- Maintains distinctive features (jawlines, facial modifications, etc.)

## Results

### Neural Style Transfer Analysis

**Key Findings:**

1. **Style Matching**: Styles similar to content image backgrounds produced better results
2. **Facial Structure Impact**: Different styled renderings work better with different facial structures
3. **Training Data Bias**: Models perform better on faces similar to training data

**Example Results:**
- **The Weeknd** (Post-plastic surgery face): Cubism and Surrealism produced superior results
- **Wesley Snipes** (Darker skin tone): Styles with muted tones (Cubism, Fauvism) performed better
- **Lady Gaga**: Consistently good results across all styles

### StarGAN v2 Face Synthesis Results

- Successfully translates facial attributes across genders
- Preserves distinctive features (tattoos, scars, facial modifications)
- Maintains pose and identity
- Generates realistic high-resolution outputs
- Supports domain-specific feature transfer

See `stargan-result/` folder for output examples.

## Dataset Information

### Art Styles (10 total)
- Classical: Classicism, Renaissance
- Modern: Contemporary, Modern Art, Pop Art
- Expressive: Expressionism, Fauvism, Cubism, Surrealism
- Romantic: Romanticism

### Celebrity Faces
- **Included celebrities**:
  - Female: Lady Gaga, Ariana Grande, Jennifer Lawrence, Rochelle Humes
  - Male: The Weeknd, Wesley Snipes, Chris Hemsworth, Mike Tyson, Donald Trump
- Additional faces from CelebA-HQ dataset

## Contributing

Contributions are welcome! You can:
- Improve the implementations
- Add new art styles or celebrity faces
- Enhance documentation
- Submit bug fixes or feature requests

## References

- **Neural Style Transfer**: [A Neural Algorithm of Artistic Style](https://arxiv.org/abs/1508.06576) - Gatys et al.
- **StarGAN v2**: [StarGAN v2: A Diverse Image-to-Image Translation Framework for Human Faces](https://arxiv.org/abs/1912.01381) - Choi et al.
- **VGG Network**: [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) - Simonyan & Zisserman
- **CelebA-HQ Dataset**: [Progressive Growing of GANs for Improved Quality, Stability, and Variation](https://arxiv.org/abs/1710.10196)

## License

This project is provided for educational purposes. Please respect the licenses of any third-party datasets and models used.

## Acknowledgments

- CS585 Course Project
- CelebA-HQ dataset creators
- Clova AI for StarGAN v2 implementation
- PyTorch community

---

For detailed technical information about each component, see the documentation in the `Style-Transfer-GAN/` directory.
