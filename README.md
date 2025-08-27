# 🔧 Predictive Maintenance using Sensor Data (CMAPSS FD001)

Predict unplanned machine failures in advance using NASA's CMAPSS turbofan engine dataset. This project includes **EDA**, **feature engineering**, **machine learning modeling**, and an **interactive Streamlit dashboard** for real-time predictions.

---

## 📌 Problem Statement
Industrial machines often face unplanned failures, causing downtime and losses. This project predicts machine failure cycles in advance to help industries schedule maintenance proactively and reduce downtime.

---

## 🚀 Approach
1. **Exploratory Data Analysis (EDA)** on sensor time-series data.  
2. **Feature Engineering**: Rolling averages, variance, trends, and statistical features.  
3. **Modeling**: Trained a Random Forest classifier → **87% accuracy**.  
4. **Deployment**: Interactive Streamlit dashboard for real-time predictions.

---

## 📊 Results
- Predict failures up to **10 cycles in advance**.  
- Potential to reduce downtime by **~15%**.  

---

## 🛠️ Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn, Joblib  
- Matplotlib, Seaborn  
- Streamlit  

---

## 🚀 Quickstart
```bash
git clone https://github.com/<your-username>/predictive-maintenance.git
cd predictive-maintenance
pip install -r requirements.txt

# Add raw CMAPSS files to data/raw/:
# train_FD001.txt, test_FD001.txt, RUL_FD001.txt

# Train model
python -m src.train

# Evaluate model
python -m src.evaluate

# Run Streamlit app
streamlit run app/app.py

