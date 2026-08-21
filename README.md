# Label-Assist

An AI-assisted image labeling tool that reduces manual annotation effort using active learning.

Instead of manually labeling every image, Label-Assist learns from the labels provided by the user and intelligently selects the images that are most uncertain or informative for the next labeling step.

## Problem

Manually labeling large image datasets is slow and repetitive.

Many images are relatively easy for a classifier to identify and provide limited additional information after similar examples have already been labeled. The main challenge is identifying the images that are most difficult for the model.

Label-Assist addresses this problem using active learning and uncertainty sampling.

## How It Works

1. **Upload Images**

   * Upload a ZIP file containing images.
   * Define the class labels, such as `Cat`, `Dog`, or `Bird`.

2. **Feature Extraction**

   * Each image is passed through a pretrained ResNet-18 model.
   * ImageNet weights are used.
   * The final fully connected layer is removed to extract feature vectors.

3. **Seed Phase**

   * The first 10 images are selected randomly by default.
   * These images provide the initial labeled dataset.

4. **Active Learning**

   * A Logistic Regression classifier is trained using the labeled examples.
   * Entropy-based uncertainty sampling identifies the image the model is least confident about.

5. **Label and Repeat**

   * The user labels the selected image.
   * The classifier is retrained.
   * The system selects the next most informative image.

6. **Export**

   * The labeled dataset can be downloaded as `labels.csv`.

## Tech Stack

* **Frontend:** Streamlit
* **Feature Extraction:** PyTorch, Torchvision
* **Pretrained Model:** ResNet-18
* **Active Learning:** scikit-activeml
* **Machine Learning:** Scikit-learn Logistic Regression
* **Image Processing:** Pillow
* **File Handling:** Python zipfile

## Installation

```bash
git clone https://github.com/amaanbkn/Label-Assist-app-.git
cd Label-Assist-app-
pip install -r requirements.txt
streamlit run app.py
```

## Usage

1. Create a ZIP file containing your unlabeled images.
2. Supported formats include `.png`, `.jpg`, and `.jpeg`.
3. Upload the ZIP file.
4. Enter at least two comma-separated class labels.
5. Click **Start Labeling Session**.
6. Label the images presented by the application.
7. The first 10 images are selected randomly.
8. After the seed phase, the AI selects the most informative images.
9. Download the resulting `labels.csv`.

## Project Structure

```text
Label-Assist-app-/
├── app.py                 # Streamlit application and active learning loop
├── feature_extractor.py   # ResNet-18 feature extraction utilities
├── features.pkl           # Cached extracted features
└── labels.csv             # Example labeled output
```

## Active Learning Workflow

```text
Unlabeled Images
       ↓
ResNet-18 Feature Extraction
       ↓
Initial Random Samples
       ↓
User Labels Images
       ↓
Logistic Regression
       ↓
Uncertainty Sampling
       ↓
Most Informative Image
       ↓
User Labels Image
       ↓
Model Retraining
       ↓
Repeat
       ↓
Export labels.csv
```

## Why This Project Matters

Label-Assist goes beyond a basic image-labeling interface.

It implements a real active learning loop where the model continuously learns from user-provided labels and selects the most uncertain samples for annotation.

This approach can reduce the amount of manual labeling required for image classification projects.

## Future Improvements

* Add multiple active learning query strategies
* Support batch labeling
* Persist sessions across browser refreshes
* Add real-time accuracy and learning-curve visualizations
* Improve dataset management and annotation workflows
