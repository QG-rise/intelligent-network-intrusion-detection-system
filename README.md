# ML-IDS-Machine-Learning-Enhanced-Intrusion-Detection-System
An intelligent cybersecurity solution that uses machine learning to detect network intrusions by analyzing the CICIDS2017 dataset. This project is ideal for roles like SOC Analyst, Security Analyst, and those entering the cyber threat detection field.

## 📌 Features
- 📥 Parses and processes the CICIDS2017 dataset
- 🤖 Preprocesses data and trains ML models (Random Forest by default)
- 📊 Displays real-time prediction results and metrics via a Streamlit dashboard
- 🔐 Focused on practical application for Security Operations Centers (SOCs)

## 📁 Project Structure
```
ML-IDS-Machine-Learning-Enhanced-Intrusion-Detection-System/
├── datasets/
│   ├── CSVs/
│   │   ├── GeneratedLabelledFlows/
│   │   └── MachineLearningCSV/
│   ├── temp/
│   ├── X.csv
│   ├── y.csv
│   ├── cicids2017-1.csv
│   ├── cicids2017-2.csv
│   └── cicids2017.csv
├── models/
│   ├── rf_model.joblib
│   └── rf_model2.joblib
├── scripts/
│   ├── dashboard.py
│   ├── dataset_preprocess.py
│   ├── env_check.py
│   └── train_model.py
├── .gitignore
├── .python-version
├── .venv/
├── LICENSE
├── pyproject.toml
├── README.md
└── uv.lock
```

## 🛠️ Tech Stack
- Python 3.x
- Pandas, Scikit-learn, Joblib
- Streamlit for dashboard UI
- CICIDS2017 as the labeled dataset
- uv for dependency management

## ⚙️ How to Run

1. **Install dependencies**
   ```bash
   uv sync
   ```

2. **Preprocess the dataset**
   ```bash
   uv run scripts/dataset_preprocess.py
   ```

3. **Train the ML model**
   ```bash
   uv run scripts/train_model.py
   ```

4. **Launch the dashboard**
   ```bash
   uv run streamlit run scripts/dashboard.py
   ```

## 📈 Evaluation Metrics
- Accuracy: ~99.99%
- Precision, Recall, F1-score per class
- Confusion Matrix and Classification Report
- Model performs exceptionally well on balanced and unbalanced classes due to ensemble learning and feature diversity

## 👨‍🏫 Use Cases
- Real-world SOC simulation project
- Academic demonstration of ML for security
- Benchmarking ML models for intrusion detection

## 📌 Future Scope
- Integrate with live packet capture tools (like tcpdump or Scapy)
- Deploy dashboard via Docker or cloud (AWS/GCP)
- Enhance with deep learning (LSTM, autoencoders)
- Add Snort log integration for real-time alert analysis

## 📌 Output

*Screenshots will be uploaded later*

## 🧪 Evaluation & Testing
After running the training and dashboard modules, evaluate the model using:
- Classification Report
- Accuracy/F1-score
- Real-time prediction testing via the dashboard

## 🛡️ Security Features & Suggestions
- ML-enhanced behavioral detection
- Model can be extended with:
  - Online learning capabilities
  - Deep anomaly detection (LSTM/Autoencoders)
  - Real-time packet capture with Scapy
  - API-based log feeding (e.g., ELK/Suricata integration)
  - Snort log integration for signature-based detection

## 📄 License
MIT License