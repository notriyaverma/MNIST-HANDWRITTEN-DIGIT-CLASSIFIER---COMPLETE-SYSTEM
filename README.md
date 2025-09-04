# **Handwritten Digit Classifier using MNIST**

This project demonstrates the process of building a **convolutional neural network (CNN)** to classify handwritten digits from the **MNIST dataset**. The project covers key stages from data preparation to model evaluation. ✍️

---

### **Key Objectives**

* **Image Preprocessing**: Prepare the image data for use with a neural network. This involves tasks such as **normalization** and **reshaping** to ensure the data is in the correct format and scale for training.
* **Neural Network Basics**: Implement a basic neural network architecture. This project uses a CNN, which is particularly effective for image classification tasks.
* **Evaluation Metrics**: Assess the performance of the trained model using standard evaluation metrics. This includes generating a **confusion matrix** to visualize the model's performance on different digit classes.

---

### **Core Deliverables**

* **Data Loader**: A Python script or function to load and preprocess the MNIST dataset, including splitting it into training and testing sets.
* **CNN Model**: The complete code for the CNN architecture, built using TensorFlow/Keras, for classifying the handwritten digits.
* **Confusion Matrix**: A visualization that shows the number of correct and incorrect predictions for each digit class, providing a detailed breakdown of the model's performance.

---

### **Project Workflow**

1.  **Data Loading**: The MNIST dataset is loaded directly from TensorFlow/Keras.
2.  **Preprocessing**: The pixel values of the images are normalized to a range of $[0, 1]$ and the data is reshaped to be compatible with the CNN model.
3.  **Model Building**: A CNN model is constructed with convolutional, pooling, and dense layers.
4.  **Model Training**: The model is trained using the preprocessed training data.
5.  **Model Evaluation**: The trained model is evaluated on the test data, and a confusion matrix is generated to analyze the results.

---

### **Technologies Used**

* **Python**: The core programming language for the project.
* **TensorFlow/Keras**: The deep learning framework used to build, train, and evaluate the CNN model.
