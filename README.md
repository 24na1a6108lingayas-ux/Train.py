# 🧠 Brain Tumor Detection using Deep Learning

## 📌 Overview
This project is a deep learning-based Brain Tumor Detection system that classifies MRI brain scan images as either **Tumor** or **No Tumor**. The model is built using TensorFlow/Keras and a Convolutional Neural Network (CNN) to provide accurate image classification.

## ✨ Features
- Detects brain tumors from MRI images.
- Image preprocessing and normalization.
- CNN-based deep learning model.
- Model training with validation.
- Early stopping to prevent overfitting.
- Predicts whether a brain MRI contains a tumor.

## 🛠️ Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn

## 📂 Project Structure

```
Brain-Tumor-Detection/
│── dataset/
│── train.py
│── predict.py
│── model.h5
│── requirements.txt
│── README.md
```

## 📥 Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/Brain-Tumor-Detection.git
```

2. Navigate to the project folder:
```bash
cd Brain-Tumor-Detection
```

3. Install the required libraries:
```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Train the model:

```bash
python train.py
```

Predict using the trained model:

```bash
python predict.py
```

## 📊 Dataset
The project uses a Brain MRI dataset containing two classes:
- Tumor
- No Tumor

## 📈 Model
- Convolutional Neural Network (CNN)
- Image Rescaling
- Validation Split
- Early Stopping

## 🚀 Future Enhancements
- Multi-class tumor classification.
- Web application using Flask.
- Real-time prediction interface.
- Improved model accuracy using transfer learning.

## 👨‍💻 Author
**Dheeraj Kumar**

## 📄 License
This project is for educational and learning purposes.
