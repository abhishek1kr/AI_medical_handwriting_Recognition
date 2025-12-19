# AI Medical Handwriting Recognition System

This project is a Deep Learning-based application designed to recognize and decipher doctors' handwriting, specifically focusing on medicine names. It utilizes a Convolutional Neural Network (CNN) to classify handwritten text images into specific medicine categories.

## 📌 Project Overview

The system automates the process of reading handwritten medical prescriptions. It includes modules for training a model on handwriting datasets, evaluating its performance, and a user-friendly GUI for real-time or file-based prediction.

## ✨ Key Features

*   **Deep Learning Model**: Custom CNN architecture trained on handwriting datasets.
*   **Real-time Recognition**: Capability to recognize handwriting from live video feeds or video files.
*   **Image Prediction**: Upload static images of handwritten text for instant identification.
*   **User-friendly GUI**: Built with Tkinter for easy interaction (upload images/videos).
*   **Logging System**: Automatically logs predictions with timestamps and confidence scores to a CSV file.
*   **Confidence Scoring**: Displays the top 3 likely matches with their probability scores.

## 🛠️ Tools & Technologies Used

*   **Language**: Python
*   **Deep Learning Framework**: TensorFlow / Keras
*   **Computer Vision**: OpenCV (`cv2`)
*   **Data Handling**: Pandas, NumPy
*   **GUI**: Tkinter
*   **Image Processing**: Pillow (PIL)

## 📂 Project Structure

*   `index.py`: The main script for training the CNN model. It loads data, augments it, trains the model, and saves it as `doctor_handwriting_model.keras`.
*   `live_camera_dedection.py`: A comprehensive GUI application that allows users to select images or videos for prediction using the trained model. It also handles logging.
*   `result.py`: A streamlined GUI specifically for uploading single images and getting immediate predictions with confidence scores.
*   `Training/`, `Testing/`, `Validation/`: Directories containing the dataset images and their corresponding CSV labels.
*   `captured_log.csv`: Stores the history of predictions made by the system.
*   `captured_images/`: Stores processed images from predictions.

## 🚀 How to Use

### 1. Prerequisites
Ensure you have Python installed. You will need the following libraries:

```bash
pip install tensorflow pandas numpy opencv-python pillow
```

### 2. Training the Model
If you want to retrain the model or train it from scratch:
1.  Ensure your data is placed correctly in the `Training`, `Validation`, and `Testing` folders.
2.  Run the training script:
    ```bash
    python index.py
    ```
    This will generate the `doctor_handwriting_model.keras` file.

### 3. Running Predictions
To use the application for recognizing handwriting:

**Option A: Comprehensive Dashboard (Image & Video)**
```bash
python live_camera_dedection.py
```
*   Select "Select Image" to choose a `.jpg` or `.png` file.
*   Select "Select Video" to process a video file.
*   Results are shown in a popup and logged to CSV.

**Option B: Simple Image Checker**
```bash
python result.py
```
*   Click "Upload Image".
*   The predicted medicine name and confidence level will be displayed on the screen.

## 🌟 Benefits

*   **Error Reduction**: Helps pharmacists and patients accurately interpret unclear handwriting, reducing medication errors.
*   **Digitization**: Facilitates the digitization of physical medical records.
*   **Efficiency**: SPEEDS up the prescription processing workflow in pharmacies.
*   **Accessibility**: Makes medical information more accessible to patients who struggle to read prescriptions.

## 📝 Logs & Outputs
*   **Logs**: Check `captured_log.csv` for a history of all predictions made, including the top 3 guesses and their confidence.
*   **Snapshots**: Analyzed frames are saved in the `captured_images` folder for review.
