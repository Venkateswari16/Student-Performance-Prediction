import streamlit as st
import pandas as pd
import pickle

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page settings
st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

# ---------- UI STYLE ----------
st.markdown("""
<style>
body {
    background-color: #EAF6FF;
}
.title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #0B5394;
}
.box {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.15);
}
.output {
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    color: #0B5394;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.markdown("<div class='title'>🎓 Student Performance Prediction</div>", unsafe_allow_html=True)
st.markdown("<center>Predict student performance using Machine Learning 📊</center><br>", unsafe_allow_html=True)

# ---------- INPUT BOX ----------
with st.container():
    st.markdown("<div class='box'>", unsafe_allow_html=True)

    hours = st.number_input("📚 Hours Studied", 0, 24, 10)
    score = st.number_input("📝 Previous Scores", 0, 100, 85)
    activity = st.selectbox("🎯 Extracurricular Activities", ["Yes", "No"])
    sleep = st.number_input("😴 Sleep Hours", 0, 12, 8)
    papers = st.number_input("📄 Sample Papers Practiced", 0, 50, 5)

    activity = 1 if activity == "Yes" else 0

    if st.button("🔍 Predict Performance"):
        user_data = pd.DataFrame({
            "Hours Studied": [hours],
            "Previous Scores": [score],
            "Extracurricular Activities": [activity],
            "Sleep Hours": [sleep],
            "Sample Question Papers Practiced": [papers]
        })

        scaled_data = scaler.transform(user_data)
        prediction = model.predict(scaled_data)[0]

        st.markdown(f"""
        <div class='output'>
        🎯 Predicted Performance Index <br>
        ⭐ {round(prediction, 2)}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------- FOOTER ----------
st.markdown("<br><center>💡 Student Performance Prediction | ML Project</center>", unsafe_allow_html=True)