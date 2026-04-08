# 🛡️ CyberSentinel

### Hybrid CNN–LSTM Model for Network Attack Attribution & Forensic Reconstruction


## 📌 Overview

CyberSentinel is an intelligent network security system that uses a **Hybrid CNN–LSTM deep learning model** to detect cyber attacks, identify attacker sources, and reconstruct attack timelines. The system provides real-time monitoring through an interactive dashboard.


## 🚀 Features

* 🔍 Real-time network attack detection
* 🧠 Hybrid CNN + LSTM deep learning model
* 🎯 Attack attribution (source IP identification)
* 🕵️ Forensic reconstruction (attack timeline analysis)
* 📊 Interactive dashboard using Streamlit
* 📁 CSV upload for live traffic analysis
* 📈 Performance comparison with ML models


## 🏗️ Project Architecture

Network Traffic
      ↓
Data Preprocessing
      ↓
Feature Extraction
      ↓
CNN + LSTM Model
      ↓
Attack Detection
      ↓
Attribution (IP)
      ↓
Forensic Timeline
      ↓
Dashboard Visualization

## 📦 Modules

* Dataset Generation
* Data Preprocessing
* Feature Selection & Scaling
* Hybrid CNN–LSTM Model
* Attack Detection
* Attack Attribution
* Forensic Reconstruction
* Evaluation
* Visualization Dashboard


## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* Scikit-learn
* Pandas, NumPy
* Streamlit
* Plotly / Matplotlib
* Wireshark (optional)


## 📊 Output Screenshots

### 🖥️ Dashboard
<img width="1920" height="1080" alt="Screenshot 2026-04-08 095918" src="https://github.com/user-attachments/assets/7ff75941-6479-4a23-ba7d-3255b86b328d" />


### 🧠 Model Training

![Uploading Screenshot 2026-04-08 084324.png…]()


### 📡 Live Detection

![Uploading Screenshot 2026-04-08 084426.png…]()


### 📈 Attack Analysis

![Uploading Screenshot 2026-04-08 084324.png…]()


## 📂 Project Structure

CyberSentinel/
│── app.py
│── model/
│   ├── cnn_lstm_model.h5
│── data/
│   ├── KDDTrain+.txt
│── modules/
│   ├── preprocessing.py
│   ├── model.py
│   ├── detection.py
│── screenshots/
│── requirements.txt

## ⚙️ Installation

bash
git clone https://github.com/your-username/CyberSentinel.git
cd CyberSentinel
pip install -r requirements.txt

## ▶️ Run the Project

bash
streamlit run app.py

## 📊 Model Performance

* Accuracy: ~95%
* Precision: ~94%
* Recall: ~93%
* F1-Score: ~94%

## 🔮 Future Enhancements

* Real-time packet capture integration
* Federated learning implementation
* Cloud deployment (AWS/Azure)
* Email/SMS alert system
* Explainable AI (XAI)

## 👨‍💻 Author

Vikram M
M.Sc Computer Science (Cyber Security)

## 📜 License

This project is for academic and research purposes.


Just tell 👍
