# 🎮 CS:GO Round Winner Prediction System

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-2ecc71?style=for-the-badge)
![LaTeX](https://img.shields.io/badge/LaTeX-IEEE%20Format-008080?style=for-the-badge&logo=latex&logoColor=white)

An end-to-end Machine Learning and Deep Learning pipeline designed to predict the winning team of a round in Counter-Strike: Global Offensive (CS:GO) based on mid-round snapshot data. This project encompasses comprehensive data engineering, feature optimization, predictive modeling, and a standalone desktop application.

---

## 📄 Project Documentation
The complete research and development process is documented in two comprehensive files included in this repository. Clicking on the links below will open them directly in your browser:
* 📘 **[IEEE Conference Paper (4-Page Summary)](./Emine_Ayca_Kul_CSGO_Prediction.pdf)** - Concise academic paper detailing the methodology, feature pruning, mathematical asymmetries, and final benchmarking results.
* 📕 **[Detailed Project & Analysis Report](./CSGO_Detailed_Project_Report.pdf)** - In-depth technical report explaining the dataset characteristics, step-by-step feature engineering choices, and comprehensive model evaluations.

---

## 🧠 System Architecture & Workflow
The implementation is structured into a 2x2 matrix pipeline to ensure high generalizability and minimal computational complexity:

1. **Data Engineering:** Categorical encoding (Label & One-Hot), Pearson global correlation analysis, and advanced feature pruning (reducing the feature space from 96 to 34 attributes).
2. **Machine Learning Pipeline:** K-Fold cross-validation, data standardization, and benchmark training across 5 traditional classifiers (Logistic Regression, KNN, SVM, Random Forest, XGBoost) along with raw untreated data comparisons.
3. **Deep Learning Pipeline:** Architecture design and evaluation of sequential/perceptual networks (Multi-Layer Perceptron, 1D-CNN, LSTM) utilizing dropout (20%-30%) and Early Stopping control mechanisms.
4. **Evaluation & Deployment:** Champion model identification, post-selection SMOTE noise analysis, model serialization, and integration into a Python-based desktop GUI.

---

## 📊 Key Feature Engineering & Domain Insights

### 🛠️ Feature Pruning & Multicollinearity
A global correlation assessment identified extreme multicollinearity between surviving player counts and cumulative team health pools:
* `t_players_alive` vs `t_health` ($r = 0.96$)
* `ct_players_alive` vs `ct_health` ($r = 0.97$)

To prevent weight distortion in linear models (Logistic Regression) and variance inflation in distance-based models (KNN), the cumulative health metrics were systematically excluded, prioritizing the player count features due to their superior direct correlation with the target variable.

### ⏳ Asymmetric Dynamics & `bomb_time_pressure`
A unique non-linear contextual metric, `bomb_time_pressure`, was synthesized by fusing `bomb_planted` and `time_left` to mathematically capture the tactical paradigm shift mid-round:
* **Pre-plant:** The entire burden of time rests on the Terrorist (T) faction to execute strategies.
* **Post-plant:** The 40-second detonation countdown initiates, instantly flipping the absolute psychological and tactical pressure to the Counter-Terrorist (CT) faction, forcing an aggressive retake posture against pre-aimed crossfires.

---

## 🚀 Model Benchmarking & Results

The models were rigorously evaluated using an 80/20 train/test split. Tree-based ensemble algorithms demonstrated clear superiority over both traditional baselines and deep learning architectures due to the highly interdependent, tabular nature of the CS:GO match statistics.

| Model Architecture | Accuracy | Key Notes & Evaluation |
| :--- | :---: | :--- |
| **Random Forest (Champion)** | **84.96%** | Optimized ensemble structure capturing complex non-linear tactical synergies. Inference speed of **~6.5 ms** per record. |
| XGBoost | ~83.5% | Strong gradient boosted performance but slightly lagged behind Random Forest in generalization stability. |
| Support Vector Machine (SVM) | ~81.2% | High computational complexity; extremely long training cycles even on the reduced 34-feature matrix. |
| K-Nearest Neighbors (KNN) | ~80.1% | Distance-based metrics heavily influenced by scaling choices. |
| Logistic Regression | ~78.4% | Failed to capture complex tactical co-dependencies (e.g., weapon-armor-economy synergies). |
| Deep Learning (MLP, 1D-CNN, LSTM) | 75.0% - 77.0% | Stabilized within this lower band; inherently optimized for perceptual/sequential data rather than structured tabular arrays. |

### ⚖️ Data Balancing (SMOTE) Analysis
Applying SMOTE to the serialized champion model resulted in a negligible accuracy degradation (from 84.96% to 84.88%). This confirms that the original dataset was already naturally balanced (50.98% CT vs 49.02% T victories), and introducing synthetic instances introduced semantic noise rather than refining decision boundaries.

---

## 💻 Standalone Desktop Application
The serialized Random Forest champion model was integrated into a production-ready desktop graphical user interface (GUI) built with **CustomTkinter**.
* **Real-Time Predictions:** Users can input active round variables (economy, weapon distributions, active utilities, map, bomb status, and time constraints).
* **Ultra-Low Latency:** Features an inference time of **~6.5 milliseconds per snapshot**, satisfying the immediate constraints required for live match analytics.

---

## 📂 Repository Contents
* `main.ipynb` - Complete Jupyter Notebook containing the data preprocessing, correlation heatmaps, model training cycles, and ROC/AUC curve generation.
* `Emine_Ayca_Kul_CSGO_Prediction.pdf` - Clean, compiled IEEE conference format publication.
* `CSGO_Detailed_Project_Report.pdf` - Comprehensive project report detailing full engineering choices and tactical breakdowns.

---
**Developed by:** Emine Ayça Kul  
**Academic Affiliation:** Department of Computer Engineering, Biruni University, Istanbul, Turkey.
