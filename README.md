🔐 PhishShield AI

An AI-based phishing detection system that analyzes URLs using machine learning and evaluates model robustness through adversarial attack simulation.

---

🚀 Overview

PhishShield AI is designed to detect phishing URLs by extracting key features from input links and applying a machine learning model for classification.

Unlike basic detection systems, this project also includes adversarial testing, where modified URLs are generated to test how easily the model can be bypassed.

---

🔍 Features

- 🔐 Detects phishing, suspicious, and safe URLs
- 🧠 Machine learning-based classification
- ⚙️ Custom feature extraction from URLs
- ⚔️ Adversarial attack simulation
- 📊 Confidence score and prediction output
- 💡 Explainable results for better understanding

---

🧠 How It Works

URL → Feature Extraction → ML Model → Prediction → Adversarial Testing

1. URL is input by user
2. Features are extracted (length, keywords, structure, etc.)
3. Logistic regression model predicts class
4. Adversarial module modifies URL
5. System evaluates robustness

---

📊 Dashboard Preview

<img width="1908" height="1069" alt="image" src="https://github.com/user-attachments/assets/919dc139-b2c3-4d11-8ed9-c13ed718cbec" />
<img width="1919" height="1018" alt="image" src="https://github.com/user-attachments/assets/09710b13-66d5-4d95-8004-456d5073b6b5" />
<img width="1919" height="818" alt="image" src="https://github.com/user-attachments/assets/a169e9ec-5466-4009-9d4a-1104adb0599d" />
<img width="1919" height="1023" alt="image" src="https://github.com/user-attachments/assets/48594d69-989d-4049-aa5a-fd43af46e1f9" />





- URL input interface
- Prediction result
- Confidence score
- Adversarial test results

---

⚙️ Installation

git clone https://github.com/mithilesh241125/phishshield-ai
cd phishshield-ai
pip install -r requirements.txt
python app.py

---

🛠️ Technologies Used

- Python
- Flask
- Scikit-learn
- Logistic Regression
- Feature Engineering

---

📂 Project Structure

phishshield-ai/
│
├── app.py
├── model.py
├── feature_extractor.py
├── dataset.csv
├── templates/
├── static/
├── requirements.txt
└── README.md

---

🎯 Use Case

This project demonstrates how phishing detection systems work and how attackers may attempt to bypass them using adversarial techniques.

It combines both defensive (detection) and offensive (attack simulation) approaches in cybersecurity.

---

🚀 Future Improvements

- Deep learning-based detection
- Real-time browser extension
- Integration with threat intelligence APIs
- Improved adversarial attack strategies

---

📌 Author

Mithilesh R
🔗 https://github.com/mithilesh241125
