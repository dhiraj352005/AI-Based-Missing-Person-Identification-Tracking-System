<div align="center">

# 🔍 AI-Based Missing Person Identification & Tracking System

### Artificial Intelligence | Deep Learning | Generative AI | Data Analytics | Computer Vision

An AI-powered platform designed to assist in identifying and tracking missing persons through facial recognition, intelligent image processing, predictive matching, and interactive geospatial analytics.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=mediapipe&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-8A2BE2?style=for-the-badge)
![Generative AI](https://img.shields.io/badge/Generative_AI-10A37F?style=for-the-badge)
![Data Analytics](https://img.shields.io/badge/Data_Analytics-0078D4?style=for-the-badge)

<br>

**[Overview](#-project-overview) • [Features](#-key-features) • [Architecture](#-system-architecture) • [Screenshots](#-application-screenshots) • [Installation](#-installation-and-setup) • [Research](#-research-and-innovation)**

</div>

---

## 📌 Project Overview

The **AI-Based Missing Person Identification & Tracking System** is an intelligent application that integrates Artificial Intelligence, Machine Learning, Deep Learning, Generative AI, Computer Vision, and Data Analytics to assist in identifying missing individuals.

The system processes structured and unstructured data, including personal records, facial images, video footage, and geographical information, to generate potential matches and support investigations.

It combines facial feature extraction, similarity-based matching, synthetic facial appearance research, and interactive dashboards into a centralized case management platform.

The project also investigates how changes in facial appearance affect the reliability of facial recognition systems.

> [!IMPORTANT]
> This is an academic research prototype. Facial recognition results represent potential matches and require independent human verification before confirming an individual's identity.

---

## 🎯 Problem Statement

Traditional missing-person identification processes face several challenges:

- Manual comparison of large volumes of photographs.
- Difficulty identifying individuals after changes in physical appearance.
- Limited integration between case records and public sightings.
- Time-consuming verification and investigation procedures.
- Lack of centralized geographical visualization.
- Difficulty analyzing structured and unstructured information together.

This project addresses these challenges through AI-assisted facial matching, automated data processing, centralized case management, and interactive visual analytics.

---

## 🚀 Key Features

| Feature | Description |
|---------|-------------|
| 🧠 AI-Powered Identification | Intelligent facial matching using machine learning and computer vision |
| 🤖 Deep Learning | CNN-based facial representations and TensorFlow experiments |
| ✨ Generative AI | Research into synthetic facial appearance variations |
| 👤 Facial Recognition | MediaPipe facial landmarks and OpenCV SFace embeddings |
| 📸 Image Processing | Automated face detection and feature extraction |
| 🎥 Video Analysis | Frame extraction and facial analysis from uploaded videos |
| 📊 Data Analytics | Analysis of case records, matching results, and geographical distributions |
| 📈 Interactive Dashboard | Visualization of registered, resolved, and unresolved cases |
| 🗺️ Geospatial Visualization | Interactive city-level maps using Folium |
| 🔍 Intelligent Matching | K-Nearest Neighbors and similarity-based matching |
| 🗄️ Database Management | Centralized storage and retrieval of case information |
| 📧 Email Notifications | Automated SMTP-based match notifications |
| 🔐 Role-Based Access | Separate permissions for administrators and officers |
| 📱 Public Portal | Mobile-friendly image and video submission interface |
| 🧪 Robustness Evaluation | Comparative analysis of facial appearance variations |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Missing Person Registration"] --> B["Data Collection"]
    C["Public Sighting Submission"] --> B

    B --> D["Data Preprocessing"]

    D --> E["Image and Video Processing"]
    D --> F["Structured Case Records"]

    E --> G["OpenCV and MediaPipe"]
    G --> H["Facial Feature Extraction"]

    H --> I["CNN Facial Embeddings"]
    H --> J["Facial Landmark Vectors"]

    I --> K["Similarity Matching"]
    J --> K

    F --> L["Centralized Database"]
    L --> K

    K --> M["Candidate Match Results"]

    M --> N["Human Verification"]
    M --> O["Case Dashboard"]

    O --> P["Geospatial Visualization"]
    O --> Q["Case Analytics"]

    N --> R["Investigation and Follow-up"]
```

---

## 🧠 Artificial Intelligence & Machine Learning

### 1. Deep Learning and CNN

Convolutional Neural Networks (CNNs) are used to learn and represent facial features for similarity analysis.

The project incorporates:

- TensorFlow-based deep learning experiments.
- CNN-based facial feature representations.
- OpenCV SFace facial embeddings.
- 128-dimensional facial feature vectors.
- Facial similarity analysis.
- Feature-based candidate matching.

Deep learning enables the system to represent complex facial characteristics numerically for comparison.

---

### 2. Computer Vision

The computer vision pipeline processes images and video frames to detect faces and extract meaningful facial features.

#### Technologies Used

- OpenCV
- MediaPipe Face Landmarker
- OpenCV YuNet
- OpenCV SFace
- Facial Landmark Extraction
- Image Preprocessing
- Video Frame Extraction

#### Processing Pipeline

```mermaid
flowchart LR
    A["Input Image"] --> B["Face Detection"]
    B --> C["Feature Extraction"]
    C --> D["Feature Vector"]
    D --> E["Face Matching"]
```

The system supports both image-based and video-based submissions.

---

### 3. K-Nearest Neighbors (KNN)

The K-Nearest Neighbors algorithm compares extracted facial feature vectors against registered records to identify the closest candidates.

#### Euclidean Distance

The similarity between two facial feature vectors can be evaluated using Euclidean distance.

$$
d(x,y) = \sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}
$$

Where:

- **x** represents the input facial feature vector.
- **y** represents the registered facial feature vector.
- **n** represents the number of features.
- A smaller distance indicates greater similarity.

#### Matching Outcomes

| Result | Interpretation |
|--------|----------------|
| 🟢 Match | Strong similarity requiring verification |
| 🟡 Possible Match | Candidate requiring additional investigation |
| 🔴 No Match | Insufficient similarity under the selected threshold |

> Similarity scores should not be interpreted as calibrated probabilities of identity.

---

## ✨ Generative AI & Synthetic Data

A key research component of this project investigates the impact of changes in facial appearance on recognition performance.

The project explores **Generative AI and synthetic facial data** to evaluate how appearance variations influence matching results.

### Microsoft DigiFace-1M Dataset

The research uses the Microsoft DigiFace-1M synthetic facial dataset to study controlled changes in facial appearance.

🔗 [Microsoft DigiFace-1M Dataset](https://github.com/microsoft/DigiFace1M)

### Facial Appearance Variations

| Variation | Research Objective |
|-----------|--------------------|
| Original Image | Establish baseline matching performance |
| Moustache | Evaluate changes caused by facial hair |
| Beard | Analyze changes in lower facial appearance |
| Hairstyle | Evaluate hairstyle-related variations |
| Hair Colour | Analyze colour-based appearance changes |
| Combined Variations | Evaluate multiple appearance modifications |

### Research Workflow

```mermaid
flowchart TD
    A["Synthetic Reference Image"] --> B["Appearance Variation"]

    B --> C["Beard and Moustache"]
    B --> D["Hairstyle"]
    B --> E["Hair Colour"]
    B --> F["Combined Variations"]

    C --> G["Facial Feature Extraction"]
    D --> G
    E --> G
    F --> G

    A --> H["Baseline Matching"]

    G --> I["Modified Image Matching"]

    H --> J["Comparative Analysis"]
    I --> J

    J --> K["Robustness Evaluation"]
```

The objective is to understand whether an individual's identity can still be matched when visible facial characteristics change.

---

## 📊 Data Analytics & Visualization

The project combines structured and unstructured data to support investigation and analytical decision-making.

### Data Sources

| Structured Data | Unstructured Data |
|-----------------|-------------------|
| Case ID | Facial Images |
| Personal Details | Uploaded Photographs |
| Age | Video Footage |
| Gender | Extracted Video Frames |
| City | Facial Appearance Variations |
| Last-Seen Location | Synthetic Facial Images |
| Case Status | Public Sighting Images |

### Data Processing Pipeline

- Data collection and preprocessing.
- Facial feature extraction.
- Numerical feature representation.
- Database storage and retrieval.
- Similarity and distance analysis.
- Comparative performance evaluation.
- Geographical data visualization.
- Dashboard-based reporting.

### Dashboard Analytics

The interactive dashboard provides:

- 📌 Total registered missing-person cases.
- ✅ Found and unresolved case counts.
- 📍 City-wise case distribution.
- 🗺️ Geographical visualization of reported cases.
- 🔎 Search and filtering capabilities.
- 📊 Case status analysis.
- 📷 Potential match information.

### Analytics Technology Stack

| Technology | Application |
|------------|-------------|
| Python | Data processing and analysis |
| SQLite | Structured data storage and querying |
| SQLModel | Database models and operations |
| Streamlit | Interactive dashboards |
| Folium | Geospatial data visualization |
| Scikit-learn | Machine learning and similarity analysis |
| OpenCV | Unstructured image and video processing |
| TensorFlow | Deep learning experiments |

---

## 📸 Application Screenshots

### 1. Missing Person Registration

Authorized officers can register a missing-person case by entering personal information, uploading a reference photograph, and providing last-seen location details.

The system automatically detects facial features for subsequent matching.

<div align="center">

<img src="./assets/screenshots/register_new_case.png" alt="Missing Person Registration" width="900"/>

</div>

---

### 2. Case Management Dashboard

The dashboard provides centralized access to registered cases, potential matches, sighting information, and case status.

Administrators can review matching results and manage case information.

<div align="center">

<img src="./assets/screenshots/view_cases.png" alt="Case Management Dashboard" width="900"/>

</div>

---

### 3. Geospatial Data Visualization

Interactive maps provide geographical insights into the distribution of missing-person cases across different cities.

The dashboard helps users identify areas with higher concentrations of reported cases and compare city-level statistics.

<div align="center">

<img src="./assets/screenshots/cases_by_city.png" alt="Geospatial Data Analytics Dashboard" width="900"/>

</div>

---

## ⚙️ Technology Stack

### Artificial Intelligence & Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![CNN](https://img.shields.io/badge/CNN-8A2BE2?style=for-the-badge)
![KNN](https://img.shields.io/badge/KNN-006400?style=for-the-badge)
![Generative AI](https://img.shields.io/badge/Generative_AI-10A37F?style=for-the-badge)

### Computer Vision

![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=mediapipe&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)

### Application & Visualization

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Folium](https://img.shields.io/badge/Folium-77B829?style=for-the-badge&logo=folium&logoColor=white)
![Mapbox](https://img.shields.io/badge/Mapbox-000000?style=for-the-badge&logo=mapbox&logoColor=white)

### Database & Security

![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)
![JWT](https://img.shields.io/badge/JWT-000000?style=for-the-badge&logo=jsonwebtokens&logoColor=white)

### Development Tools

![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)
![VS Code](https://img.shields.io/badge/VS_Code-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white)

---

## 👥 User Roles & Access Control

| Functionality | Admin | Officer | Public |
|---------------|:-----:|:-------:|:------:|
| Register Missing Person | ✅ | ✅ | ❌ |
| View All Cases | ✅ | ❌ | ❌ |
| View Own Registered Cases | ✅ | ✅ | ❌ |
| Submit Public Sightings | — | — | ✅ |
| Upload Sighting Images and Videos | — | — | ✅ |
| Execute Face Matching | ✅ | ❌ | ❌ |
| Edit Cases | ✅ | ❌ | ❌ |
| Delete Cases | ✅ | ❌ | ❌ |

---

## 💻 Installation and Setup

### Prerequisites

Make sure you have the following installed:

- Python
- Git
- pip
- Virtual Environment

### Step 1 — Clone the Repository

```bash
git clone https://github.com/dhiraj352005/AI-Based-Missing-Person-Identification-Tracking-System.git

cd AI-Based-Missing-Person-Identification-Tracking-System
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables

Copy `.env.example` to `.env` and configure the required environment variables.

```env
MAPBOX_TOKEN=your_mapbox_token

SMTP_HOST=your_smtp_host
SMTP_PORT=587
SMTP_USER=your_email
SMTP_PASSWORD=your_app_password
```

> [!WARNING]
> Never commit actual passwords, API keys, database files, or sensitive personal information to GitHub.

### Step 5 — Run the Admin and Officer Portal

```bash
streamlit run Home.py --server.port 8501
```

Open the application at:

🌐 http://localhost:8501

### Step 6 — Run the Public Submission Portal

Open another terminal and execute:

```bash
streamlit run mobile_app.py --server.port 8502
```

🌐 http://localhost:8502

The SQLite database and required facial recognition models are initialized automatically on first use.

---

## 🔐 Configuring Login Credentials

Copy `login_config.example.yml` to `login_config.yml` when using local YAML authentication.

<details>
<summary><b>Click to view authentication configuration</b></summary>

### Generate a Password Hash

```python
import bcrypt
import getpass

password = getpass.getpass("Enter password: ")

hashed_password = bcrypt.hashpw(
    password.encode(),
    bcrypt.gensalt()
)

print(hashed_password.decode())
```

### Configure Users

```yaml
credentials:
  usernames:
    demo_officer:
      name: Demo Officer
      email: officer@example.com
      city: Pune
      area: Pimpri Chinchwad
      role: Officer
      password: 'YOUR_GENERATED_PASSWORD_HASH'
```

Supported roles:

- Admin
- Officer

Multiple users can be configured according to application requirements.

</details>

---

## 🗃️ Seeding Demo Data

The application supports bulk uploading of sample records for testing and demonstration.

Use synthetic or authorized sample images in the following directories.

```text
scripts/
└── bulk_data/
    ├── reported/
    └── publicly_seen/
```

| Directory | Purpose |
|-----------|---------|
| `reported/` | Missing-person reference images |
| `publicly_seen/` | Public sighting images |

### Run Bulk Upload

```bash
python scripts/bulk_upload.py --officer demo_officer
```

The bulk upload utility:

- Processes uploaded facial images.
- Extracts facial landmarks.
- Skips images without detectable faces.
- Generates sample case metadata.
- Inserts records into the SQLite database.
- Stores image resources for application display.

Use your configured officer username when running the script.

---

## 🔬 Research and Innovation

### Research Paper

**AI-Based Missing Person Identification and Tracking System**

🏫 Department of Information Technology  
🎓 Pimpri Chinchwad College of Engineering (PCCOE), Pune

### Research Objectives

- Investigate the impact of facial appearance changes on recognition performance.
- Evaluate the effectiveness of synthetic facial data.
- Analyze matching reliability under controlled appearance variations.
- Explore deep learning-based facial representations.
- Integrate AI-assisted identification with centralized case management.
- Support investigation through interactive data visualization.

### Research Contributions

| Area | Contribution |
|------|-------------|
| Artificial Intelligence | AI-assisted candidate identification |
| Deep Learning | CNN-based facial representations |
| Generative AI | Synthetic appearance variation research |
| Machine Learning | KNN-based facial similarity matching |
| Data Analytics | Comparative analysis of matching results |
| Computer Vision | Facial landmark and image processing |
| Geospatial Analytics | Location-based case visualization |
| Software Engineering | Integrated case management platform |

---

## 📈 Model Evaluation

The research framework evaluates facial matching using the following performance metrics.

### Accuracy

$$
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
$$

### Precision

$$
Precision = \frac{TP}{TP + FP}
$$

### Recall

$$
Recall = \frac{TP}{TP + FN}
$$

### F1-Score

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

### Appearance Variation Analysis

The change in facial matching score is evaluated by comparing original and modified facial images.

$$
\Delta_v = S_v - S_0
$$

Where:

- **S₀** represents the original matching score.
- **Sᵥ** represents the modified appearance matching score.
- **Δᵥ** represents the change in matching performance.

The evaluation helps determine how facial appearance modifications influence recognition reliability.

> [!NOTE]
> Final benchmark results are pending. Performance depends on dataset composition, image quality, feature extraction, matching thresholds, and experimental conditions.

---

## 🔒 Security and Privacy

The project handles potentially sensitive personal and biometric information.

Key security and privacy considerations include:

- Role-based access control.
- Password hashing.
- Authentication and session management.
- Restricted access to registered case information.
- Local storage configuration.
- Environment-based credential management.
- Human verification of potential matches.

### Responsible AI

- Facial recognition results must be independently verified.
- Similarity scores cannot establish identity on their own.
- Synthetic data is preferred for research and public demonstrations.
- Personal information should never be exposed through public repositories.
- Automated status updates should be reviewed before real-world action.

> [!CAUTION]
> The demonstration workflow can automatically update case status and send email notifications when matching conditions are satisfied. Use synthetic records and test email accounts during demonstrations.

---

## 🔮 Future Enhancements

- [ ] Real-time CCTV integration
- [ ] FaceNet and ArcFace model evaluation
- [ ] Age progression and regression research
- [ ] Advanced Generative AI-based appearance simulation
- [ ] Enhanced analytical dashboards
- [ ] Mobile application development
- [ ] Multilingual public submission portal
- [ ] Cloud-based deployment
- [ ] Advanced model performance monitoring
- [ ] Improved facial recognition under poor lighting
- [ ] Enhanced privacy and audit mechanisms
- [ ] Integration with authorized centralized missing-person databases

---

## ❓ Frequently Asked Questions

<details>
<summary><b>Can the application work offline?</b></summary>

Facial recognition models are downloaded during initial setup and cached locally. Local processing can work afterward, although online maps and email notifications may still require an internet connection.

</details>

<details>
<summary><b>How accurate is facial recognition?</b></summary>

Performance depends on image quality, lighting, facial orientation, appearance variations, and the selected matching threshold. Front-facing, well-lit images generally provide better input quality.

</details>

<details>
<summary><b>Can multiple officers use the system?</b></summary>

Yes. Multiple officer accounts can be configured. Officers can access their own registered cases, while administrators can manage all cases.

</details>

<details>
<summary><b>Where is the application data stored?</b></summary>

The local configuration stores structured records in `sqlite_database.db` and image resources in the `resources/` directory.

</details>

<details>
<summary><b>What happens when a city is missing from the map?</b></summary>

Check the `CITY_COORDS` dictionary in `Home.py` and add the required geographical coordinates.

</details>

<details>
<summary><b>Can the public portal be hosted separately?</b></summary>

Yes. The officer and public portals use separate Streamlit entry points. Both require access to the appropriate shared database and image resources.

</details>

---

## 📚 References and Acknowledgements

This project uses or draws inspiration from the following technologies and research resources.

- [Microsoft DigiFace-1M](https://github.com/microsoft/DigiFace1M)
- [TensorFlow](https://www.tensorflow.org/)
- [OpenCV](https://opencv.org/)
- [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [Scikit-Learn](https://scikit-learn.org/)
- [Streamlit](https://streamlit.io/)
- [Folium](https://python-visualization.github.io/folium/)
- [SQLModel](https://sqlmodel.tiangolo.com/)
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo)

---

## 👨‍💻 Research Paper Authors

| Name | Institution |
|------|-------------|
| Sachin Sanap | PCCOE, Pune |
| **[Dhiraj Raut](https://github.com/dhiraj352005)** | PCCOE, Pune |
| Abhishek Raj | PCCOE, Pune |
| Vaibhav Hatwate | PCCOE, Pune |
| Babita Jane | PCCOE, Pune |

**Department of Information Technology**  
Pimpri Chinchwad College of Engineering, Pune, India.

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.

```bash
git checkout -b feature/new-feature
```

3. Commit your changes.

```bash
git commit -m "Add new feature"
```

4. Push your branch.

```bash
git push origin feature/new-feature
```

5. Open a Pull Request.



<div align="center">

## 👨‍💻 Connect With Me

### Dhiraj Raut

**B.Tech Information Technology | PCCOE Pune | 2027**

**Software Development • Artificial Intelligence • Machine Learning • Data Analytics**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/dhirajuraut/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/dhiraj352005)
[![LeetCode](https://img.shields.io/badge/LeetCode-FFA116?style=for-the-badge&logo=leetcode&logoColor=black)](https://leetcode.com/u/dhiraj_raut05/)
[![Gmail](https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:dhiraj352005@gmail.com)

---

### ⭐ If you find this project useful, consider giving it a star!

**Building intelligent solutions for real-world social challenges.**

</div>
