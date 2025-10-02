# pyspark-da2
Covid19 X-ray Image Classification using PySpark
This project classifies Covid19 chest X-ray images using PySpark MLlib. The model predicts whether an X-ray image belongs to a Covid19 patient or not.

Dataset
Dataset: Covid19-dataset
Contains X-ray images of **Covid19, Normal, and Pneumonia patients.
Images resized to 64x64 pixels, converted to grayscale, and normalized.
Methodology
Data Loading

Images loaded from local directories.
Limited to a few images per class for faster processing.
Preprocessing

Images flattened into 1D arrays → feature vectors.
Pixel values normalized between 0 and 1.
Label Encoding

Class labels converted to numeric values using StringIndexer.
Train/Test Split

80% training and 20% testing data.
Model Training

Logistic Regression used on feature vectors.
Prediction & Evaluation

Predicted labels mapped back to original class names.
Accuracy evaluated using MulticlassClassificationEvaluator.
Visualization

Sample images displayed with actual vs predicted labels.
Requirements
Python 3.x
PySpark
Pandas
NumPy
Pillow
Matplotlib
Install required packages using:

pip install pyspark pandas numpy pillow matplotlib
