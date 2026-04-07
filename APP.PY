import streamlit as st
import numpy as np
import joblib
import os

# ================== CONFIG ==================
st.set_page_config(page_title="Prediksi Biaya Hidup", layout="centered")

# ================== STYLE ==================
st.markdown("""
<style>
header {visibility: hidden;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.stApp {
    background: linear-gradient(135deg, #ff9a9e, #fad0c4, #a1c4fd, #c2e9fb);
    background-size: 400% 400%;
    animation: gradientBG 10s ease infinite;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    margin-bottom: 30px;
}
</style>
""", unsafe_allow_html=True)

# ================== LOAD MODEL ==================
MODEL_PATH = "best_model_Linear Regression_70_30.joblib"
SCALER_PATH = "scaler_lr.joblib"

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

SCALER_Y_PATH = "scaler_y.joblib"
scaler_y = joblib.load(SCALER_Y_PATH) if os.path.exists(SCALER_Y_PATH) else None

# ================== HEADER ==================
st.markdown('<div class="title">💸 Prediksi Biaya Hidup Mahasiswa</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Masukkan data pengeluaran ✨</div>', unsafe_allow_html=True)

# ================== INPUT ==================
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age")
    gender = st.number_input("Gender")
    education = st.number_input("Level_of_Education")
    income = st.number_input("Monthly Income")
    accommodation = st.number_input("Student Accommodation")
    utilities = st.number_input("Utilities")
    grocery = st.number_input("Grocery Shopping")
    dining = st.number_input("Takeaways/Dining")
    transport = st.number_input("Public Transportation")
    vehicle = st.number_input("Vehicle Maintenance")
    tuition = st.number_input("Tuition Fees")

with col2:
    books = st.number_input("Books and Supplies")
    online = st.number_input("Online Courses")
    clothing = st.number_input("Clothing")
    entertainment = st.number_input("Entertainment")
    health = st.number_input("Health Expenses")
    membership = st.number_input("Memberships")
    mobile = st.number_input("Mobile Bills")
    lifestyle = st.number_input("Lifestyle Spending")
    basic_needs = st.number_input("Basic Needs")
    expense_ratio = st.number_input("Expense Ratio")
    income_squared = st.number_input("Income Squared")

# ================== BUTTON ==================
if st.button("✨ Prediksi Sekarang"):
    if model is not None:
        try:
            data = np.array([[ 
                age, gender, education, income,
                accommodation, utilities, grocery, dining,
                transport, vehicle, tuition, books,
                online, clothing, entertainment,
                health, membership, mobile,
                lifestyle, basic_needs, expense_ratio, income_squared
            ]])

            # 🔹 langsung prediksi tanpa scaler
            prediction = model.predict(data)

            # 🔹 kembalikan ke skala asli jika y pernah di-scale
            if scaler_y is not None:
                prediction = scaler_y.inverse_transform(prediction.reshape(-1,1))[0][0]
            else:
                prediction = prediction[0]

            st.markdown(f"""
            <div style="
                background: linear-gradient(90deg, #ff6a88, #ff99ac);
                padding: 25px;
                border-radius: 20px;
                text-align: center;
                font-size: 26px;
                font-weight: bold;
                color: white;
                box-shadow: 0px 5px 20px rgba(0,0,0,0.3);
                margin-top: 20px;
            ">
                💰 Estimasi Biaya Hidup: {prediction:,.0f}
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Error: {e}")
    else:
        st.warning("⚠️ Model belum dimuat!")