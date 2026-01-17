# PyTorch FashionMNIST Autoencoder

## 📌 Overview
This project implements an **Autoencoder using PyTorch** to perform **unsupervised learning** on the **FashionMNIST dataset**.  
The model learns **compressed feature representations** of clothing images and reconstructs the original images from those features.

Unlike classification models, this project focuses on **feature extraction and image reconstruction**, not label prediction.

---

## ❓ What is an Autoencoder?
An autoencoder is a neural network that:
- Compresses input data into a low-dimensional **latent representation**
- Reconstructs the original input from the compressed data

It consists of:
- **Encoder** – feature extraction and compression  
- **Decoder** – reconstruction of the input image  

---

## 🎯 Why This Project?
This project helps in understanding:
- Unsupervised learning
- Feature learning and dimensionality reduction
- Image reconstruction using neural networks
- Practical PyTorch training workflow

Autoencoders are commonly used in image compression, denoising, and anomaly detection.

---

## 🧠 How It Works
- **Dataset:** FashionMNIST (28×28 grayscale images)
- **Architecture:**
Encoder: 784 → 512 → 50
Decoder: 50 → 512 → 784

yaml
Copy code
- **Loss Function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Training:** 10 epochs

The trained model is saved locally and reloaded in future runs to avoid retraining.

---

## 📊 Output
The program visualizes:
- Original FashionMNIST images
- Reconstructed images produced by the autoencoder

This demonstrates how well the model learns the structure of the data.

---

## 🏗️ Project Structure
PyTorch-FashionMNIST-Autoencoder/
│
├── encoder.py
├── requirements.txt
├── README.md
└── .gitignore


## ▶️ How to Run
pip install -r requirements.txt
python encoder.py
