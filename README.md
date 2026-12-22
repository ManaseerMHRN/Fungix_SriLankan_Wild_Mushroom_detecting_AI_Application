# 🍄 FungiX – Sri Lankan Wild Mushroom Classification

**An AI-powered smartphone research prototype for classifying Sri Lankan wild mushrooms using image recognition and macro-morphological features.**


<p align="center">
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-ee4c2c?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/React%20Native-Mobile%20App-61dafb?logo=react" alt="React Native">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/XGBoost-Machine%20Learning-orange" alt="XGBoost">
  <img src="https://img.shields.io/badge/MobileNet-Image%20Screening-4c8c4a" alt="MobileNet">
  <img src="https://img.shields.io/badge/Expo-Mobile%20Development-000020?logo=expo" alt="Expo">
</p>

---

## 📌 Project Overview

FungiX is a smartphone-based mushroom classification application.
The project explores how computer vision and machine learning can support the classification of Sri Lankan wild mushrooms into two categories: **edible and poisonous**.

FungiX investigates complementary sources of information:

- **Image-based classification:** Extracts visual representations from mushroom photographs using a pretrained Vision Transformer (ViT-Small).
- **Macro-morphological classification:** Uses eight observable mushroom characteristics with an XGBoost classifier.
- **Non-mushroom image screening:** Uses a MobileNet-based to identify images that may not contain mushrooms before the main classification workflow.

The application integrates these components through a mobile interface and a FastAPI backend. The research investigates the performance of the classification approaches and their integration into a smartphone application.

> ⚠️ **Important Safety Notice**
>
> FungiX is an experimental research and educational prototype. Its predictions are not reliable evidence that a wild mushroom is safe to consume. The models have been evaluated on limited datasets and may produce incorrect classifications. Never consume wild mushrooms based on this application's predictions. Always seek identification from a qualified expert.

---

## 🎯 Research Objectives

- Develop an image-recognition model for classifying wild mushrooms using Vision Transformer technology.
- Develop a morphology-based classification model using eight macro-morphological features.
- Investigate the combination of image and morphological predictions through a late-fusion approach.
- Incorporate MobileNet-based screening to identify potential non-mushroom images.
- Integrate the classification workflow into a smartphone application.
- Evaluate and compare the performance of the developed classification models.
- Explore the potential of mobile technology to support public awareness of mushroom characteristics and biodiversity.

---

## 🧠 Machine Learning Architecture

FungiX incorporates three AI components for image screening and mushroom classification.

### 1. Vision Transformer (ViT-Small) – Image Classification

The image-classification branch uses a pretrained **Vision Transformer (ViT-Small)** to extract visual features from mushroom photographs.

The extracted 384-dimensional feature representations are processed through:

1. Pretrained ViT-Small feature extraction.
2. Feature standardization using `StandardScaler`.
3. Classification using Logistic Regression.
4. Prediction probabilities for edible and poisonous categories.

The pretrained ViT-Small backbone is used as a frozen feature extractor in the evaluated configuration.

### 2. XGBoost – Macro-Morphological Classification

The morphology branch uses an XGBoost classifier to analyze eight categorical mushroom characteristics.

| No. | Morphological feature |
|---:|---|
| 1 | Cap Shape |
| 2 | Cap Color |
| 3 | Cap Surface |
| 4 | Gill Attachment |
| 5 | Ring Number |
| 6 | Stalk Root |
| 7 | Gill Color |
| 8 | Stalk Shape |

These features provide structured information about the physical characteristics of a mushroom and are used to estimate its classification probabilities.

### 3. MobileNet – Non-Mushroom Image Screening

FungiX uses a **MobileNet-based image-screening component** as a preliminary stage in the image-processing workflow.

Its purpose is to assess whether an uploaded image is likely to contain a mushroom before it proceeds to the main mushroom-classification process. This helps separate image suitability screening from the edible-versus-poisonous classification task.

The MobileNet screening component has a different role from the ViT-Small and XGBoost classification branches:

- **MobileNet:** Screens images for potential non-mushroom content.
- **ViT-Small:** Extracts visual features for edible-versus-poisonous classification.
- **XGBoost:** Classifies mushrooms using macro-morphological characteristics.

Passing the screening stage does not confirm that an image has been correctly identified or that a mushroom is safe to consume.

### 4. Multimodal Late Fusion

The image and morphological branches produce separate classification probabilities. FungiX combines these outputs using a fixed weighted late-fusion approach.

**Fusion configuration:**

- ViT-Small image branch: 70%
- XGBoost morphology branch: 30%
- Classification threshold: 0.5

The fusion calculation is:

```text
P_fusion = (0.70 × P_ViT) + (0.30 × P_XGBoost)
```

This approach allows both visual and structured morphological information to contribute to the final prediction.

---

## 📊 Research Dataset

The research uses image and macro-morphological datasets.

### Image Dataset

| Description | Count |
|---|---:|
| Original image collection | 3,038 |
| Cleaned image collection | 2,974 |
| Edible images | 1,506 |
| Poisonous images | 1,468 |
| Training images | 2,379 |
| Validation images | 595 |

### Macro-Morphological Dataset

| Description | Count |
|---|---:|
| Total specimen records | 180 |
| Mushroom species represented | 9 |
| Development and domain-adaptation records | 126 |
| Evaluation records | 54 |

The final comparative mushroom-classification evaluation uses 54 records:

- 36 edible mushroom records.
- 18 poisonous mushroom records.

The available datasets represent a limited selection of mushroom species and should not be considered representative of all wild mushrooms found in Sri Lanka.

---

## 📈 Model Evaluation Results

The three mushroom-classification configurations were evaluated using the same 54-record evaluation dataset.

### Overall Accuracy Comparison

| Model | Correct Predictions | Accuracy |
|---|---:|---:|
| ViT-Small | 48 / 54 | 88.89% |
| XGBoost | 50 / 54 | **92.59%** |
| Fixed Late Fusion | 48 / 54 | 88.89% |

### Class-Wise Performance

| Model | Class | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|
| ViT-Small | Edible | 96.88% | 86.11% | 91.18% |
| ViT-Small | Poisonous | 77.27% | 94.44% | 85.00% |
| XGBoost | Edible | 94.44% | 94.44% | 94.44% |
| XGBoost | Poisonous | 88.89% | 88.89% | 88.89% |
| Fixed Fusion | Edible | 96.88% | 86.11% | 91.18% |
| Fixed Fusion | Poisonous | 77.27% | 94.44% | 85.00% |

### Key Research Findings

- XGBoost achieved the highest overall accuracy among the three evaluated mushroom-classification configurations.
- ViT-Small achieved 94.44% recall for the poisonous class on the evaluation dataset.
- The fixed 70:30 late-fusion approach achieved the same accuracy as the image-only model.
- The current fusion configuration did not improve overall classification accuracy.

These results demonstrate the importance of evaluating individual model performance rather than assuming that combining multiple models will automatically improve classification results.

**Evaluation limitation:** The classification results are based on only 54 specimen records representing nine species. Specimen-level independence and generalization to unseen species require further verification and evaluation.

> **MobileNet screening evaluation:** The MobileNet screening component is described separately from the 54-record mushroom-classification experiment. Add its verified test-set size and evaluation metrics here after confirming the results from the MobileNet implementation. Do not use screening results from a different model as MobileNet performance figures.

---

## 📱 Application Features

The FungiX mobile application provides a user-facing interface for interacting with the mushroom classification system.

Main application components include:

- User authentication through configured Firebase services.
- Mushroom photograph submission.
- Macro-morphological feature input.
- Communication with the backend prediction service.
- Presentation of classification results.
- Safety notices alongside prediction results.
- Access to stored application information where the corresponding feature is enabled.

---

## 🏗️ System Architecture

FungiX follows a client-server architecture that separates the mobile interface from backend model processing.

**Prediction workflow:**

1. The user submits a mushroom photograph through the mobile application.
2. The user provides the required morphological characteristics.
3. The backend receives and prepares the submitted information.
4. The MobileNet screening component assesses whether the image is likely to contain a mushroom.
5. Images accepted by the screening stage proceed to the mushroom-classification workflow.
6. The ViT-Small image branch processes the photograph.
7. The XGBoost branch processes the morphological features.
8. The fixed late-fusion component combines the prediction probabilities when both branch outputs are available.
9. The backend returns the classification result to the mobile application.

**Main architectural components:**

- React Native and Expo mobile application.
- FastAPI backend prediction service.
- MobileNet-based image screening.
- ViT-Small image-classification branch.
- XGBoost morphology-classification branch.
- Weighted late-fusion component.
- Firebase application services.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Languages | Python, TypeScript |
| Deep Learning | Tensorflow, Vision Transformer, MobileNet |
| Machine Learning | XGBoost, Scikit-learn, Logistic Regression |
| Data Processing | NumPy, Pandas |
| Backend | FastAPI |
| Mobile Development | React Native, Expo |
| Application Services | Firebase |
| Model Evaluation | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |

---

## 📂 Project Structure

The repository is organized into the following main components:

```text
Fungix_SriLankan_Wild_Mushroom_detecting_AI_Application/
│
├── ViT/                         # Vision Transformer model
│
├── XG_Boost/                    # XGBoost classification model
│
├── backend/                     # Backend services
│
├── app/                         # Mobile application screens
│
├── assets/                      # Images and application assets
│   └── morphology/              # Morphological research data
│
├── components/                  # Reusable UI components
│
├── constants/                   # Application constants
│
├── functions/                   # Firebase functions
│
├── hooks/                       # Custom application hooks
│
├── lib/                         # Supporting libraries
│
├── services/                    # Application services
│
├── utils/                       # Utility functions
│
├── multimodal_mushroom.py       # Multimodal classification
├── fusion_test.py               # Fusion testing
├── test_fusion_local.py         # Local fusion testing
├── test_vit_only.py             # ViT-only testing
│
├── firebaseConfig.ts            # Firebase client configuration
├── package.json                 # Mobile dependencies
├── requirements.txt             # Python dependencies
├── app.json                     # Expo configuration
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

Install the following tools before setting up the project:

- Node.js and npm
- Python 3.x
- Git
- Expo Go or an appropriate mobile development environment

### 1. Clone the Repository

```bash
git clone https://github.com/ManaseerMHRN/Fungix_SriLankan_Wild_Mushroom_detecting_AI_Application.git
```

Navigate to the project directory:

```bash
cd Fungix_SriLankan_Wild_Mushroom_detecting_AI_Application
```

### 2. Set Up the Mobile Application

Install the project dependencies:

```bash
npm install
```

Start the Expo development environment:

```bash
npx expo start
```

Follow the Expo instructions to run the application on a supported device or emulator.

### 3. Set Up the Backend

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Start the backend using the FastAPI entry point and configuration provided in the backend source code.

> **Note:** The backend entry-point command, model-file locations, environment variables, and service configuration must match the actual project implementation. Check the backend files before running the service.

### 4. Configure Firebase

Configure the Firebase services required by the application using your own Firebase project credentials and the project's expected configuration.

**Security:** Never upload Firebase service-account JSON files, private keys, passwords, or secret tokens to GitHub. Configure appropriate Firebase security rules and API restrictions.

---

## 🔬 Limitations and Future Improvements

Although FungiX demonstrates the integration of image recognition and morphological classification into a mobile application, several limitations remain.

### Current Limitations

- The morphological evaluation dataset contains only 54 evaluation specimens.
- The dataset covers nine mushroom species.
- Image quality, lighting, backgrounds, and environmental conditions may influence predictions.
- Manual morphological feature entry may introduce user errors.
- The fixed fusion approach did not improve overall accuracy in the reported evaluation.
- Generalization to unseen species and geographical locations has not been established.
- MobileNet screening performance requires broader evaluation using diverse non-mushroom images and visually ambiguous examples.
- The current evaluation does not establish the application as a food-safety tool.

### Future Improvements

- Expand the dataset with more verified Sri Lankan mushroom specimens.
- Include additional species and diverse natural environments.
- Improve specimen-level dataset separation and independent evaluation.
- Investigate alternative fusion strategies and probability-calibration approaches.
- Improve morphological feature guidance for non-expert users.
- Evaluate MobileNet screening using diverse non-mushroom categories and challenging images.
- Evaluate model performance under real-world field conditions.
- Conduct further usability and public mycological literacy evaluations.


---

## 📄 License and Dataset Information

This repository is provided for research, educational, and portfolio purposes.

Please refer to the original dataset sources, model licences, and third-party software licences before redistributing or reusing their contents. Dataset availability and redistribution rights should be confirmed separately.

---

## ⭐ Acknowledgements

We acknowledge the guidance of our research supervisor, the support of the Faculty of Technology at Rajarata University of Sri Lanka, and the researchers and open-source communities whose work contributed to this project.

---

<p align="center">
  <b>FungiX – Exploring Sri Lankan Mushroom Classification Through AI</b>
  <br>
  <i>Enhancing public mycological literacy through technology and research.</i>
</p>
