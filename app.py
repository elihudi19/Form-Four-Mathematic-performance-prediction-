"""
app.py
------
Mwanza Mathematics NECTA Prediction App
Streamlit web application.

Requirements:
    pip install streamlit scikit-learn pandas joblib

Steps to run:
    1. python train_model.py          (run once to create mwanza_model.pkl)
    2. streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title='Mwanza Maths NECTA Predictor',
    page_icon='📚',
    layout='centered'
)

# ------------------------------------------------------------------
# Custom CSS styling
# ------------------------------------------------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a3c6e;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #555555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-pass {
        background-color: #d4edda;
        border-left: 6px solid #28a745;
        padding: 1rem 1.5rem;
        border-radius: 6px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #155724;
        margin-bottom: 1rem;
    }
    .result-fail {
        background-color: #f8d7da;
        border-left: 6px solid #dc3545;
        padding: 1rem 1.5rem;
        border-radius: 6px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #721c24;
        margin-bottom: 1rem;
    }
    .suggestion-box {
        background-color: #f0f4ff;
        border: 1px solid #c0ccee;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin-top: 0.5rem;
    }
    .suggestion-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #1a3c6e;
        margin-bottom: 0.6rem;
    }
    .suggestion-item {
        font-size: 0.97rem;
        color: #333333;
        margin-bottom: 0.5rem;
        padding-left: 0.5rem;
    }
    .model-info {
        font-size: 0.85rem;
        color: #777777;
        text-align: center;
        margin-top: 1rem;
    }
    .divider {
        border-top: 1px solid #e0e0e0;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Load model
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    data = joblib.load('mwanza_model.pkl')
    return data

try:
    model_data = load_model()
    model = model_data['model']
    le_school = model_data['le_school']
    le_mock = model_data['le_mock']
    lr_accuracy = model_data['lr_accuracy']
    rf_accuracy = model_data['rf_accuracy']
    best_name = model_data['best_name']
except FileNotFoundError:
    st.error(
        'Model file not found. Please run train_model.py first:\n\n'
        '    python train_model.py'
    )
    st.stop()

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown('<div class="main-title">📚 Mwanza Maths NECTA Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Predict whether a Form Four student will Pass or Fail '
    'the NECTA Mathematics examination</div>',
    unsafe_allow_html=True
)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# Model accuracy info (collapsed by default)
# ------------------------------------------------------------------
with st.expander('Model accuracy information'):
    col1, col2 = st.columns(2)
    col1.metric('Logistic Regression', f'{lr_accuracy * 100:.2f}%')
    col2.metric('Random Forest', f'{rf_accuracy * 100:.2f}%')
    st.info(f'Active model: **{best_name}**')

# ------------------------------------------------------------------
# Input form
# ------------------------------------------------------------------
st.subheader('Enter Student Information')

col_a, col_b = st.columns(2)

with col_a:
    school_type = st.selectbox(
        'School Type',
        options=['Government', 'Private'],
        help='Select whether the student attends a Government or Private school.'
    )

with col_b:
    mock_result = st.selectbox(
        'Mock Exam Result',
        options=['A', 'B', 'C', 'D', 'F'],
        help='Select the student\'s mock examination grade.'
    )

teacher_ratio = st.slider(
    'Teacher-to-Student Ratio (number of students per teacher)',
    min_value=20,
    max_value=135,
    value=60,
    step=1,
    help='Move the slider to set the number of students per teacher in the class.'
)

st.markdown(
    f'<p style="color:#555;font-size:0.9rem;">Selected ratio: '
    f'<strong>1 teacher : {teacher_ratio} students</strong></p>',
    unsafe_allow_html=True
)

# ------------------------------------------------------------------
# Predict button
# ------------------------------------------------------------------
st.markdown('')
predict_clicked = st.button('Predict NECTA Result', use_container_width=True, type='primary')

# ------------------------------------------------------------------
# Prediction and suggestions
# ------------------------------------------------------------------
if predict_clicked:
    # Encode inputs
    school_encoded = le_school.transform([school_type])[0]
    mock_encoded = le_mock.transform([mock_result])[0]

    # Build feature DataFrame with correct column names
    student_features = pd.DataFrame(
        [[teacher_ratio, school_encoded, mock_encoded]],
        columns=['teacher_to_student_ratio', 'school_type_encoded', 'mock_result_encoded']
    )

    # Run prediction
    prediction = model.predict(student_features)[0]
    probability = model.predict_proba(student_features)[0]

    fail_pct = round(probability[0] * 100, 1)
    pass_pct = round(probability[1] * 100, 1)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.subheader('Prediction Result')

    # Show result banner
    if prediction == 1:
        st.markdown(
            f'<div class="result-pass">✅ PREDICTED RESULT: PASS &nbsp;|&nbsp; '
            f'Confidence: {pass_pct}%</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-fail">❌ PREDICTED RESULT: FAIL &nbsp;|&nbsp; '
            f'Confidence: {fail_pct}%</div>',
            unsafe_allow_html=True
        )

    # Probability bar chart
    prob_df = pd.DataFrame({
        'Outcome': ['Fail', 'Pass'],
        'Probability (%)': [fail_pct, pass_pct]
    })
    st.bar_chart(prob_df.set_index('Outcome'))

    # Suggestions
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.subheader('Recommendations')

    if prediction == 0:
        st.markdown("""
<div class="suggestion-box">
    <div class="suggestion-title">⚠️ This student is at risk of failing. The following actions are recommended:</div>
    <div class="suggestion-item">1️⃣ <strong>Remedial classes:</strong> The student must join remedial Mathematics classes that focus specifically on their weak topic areas.</div>
    <div class="suggestion-item">2️⃣ <strong>Group assignments:</strong> Teachers should use group assignments to manage large classes effectively and ensure every student participates.</div>
    <div class="suggestion-item">3️⃣ <strong>Textbook sharing:</strong> The school should create a textbook-sharing or library rotation system to maximise the few available materials.</div>
</div>
""", unsafe_allow_html=True)

    else:
        st.markdown("""
<div class="suggestion-box">
    <div class="suggestion-title">✅ This student is on track to pass. Keep up the momentum:</div>
    <div class="suggestion-item">1️⃣ <strong>Maintain discipline:</strong> Teachers must encourage the student to keep up their current study discipline and avoid overconfidence.</div>
    <div class="suggestion-item">2️⃣ <strong>Peer tutoring:</strong> The student must engage in peer tutoring to help classmates, which also sharpens their own skills.</div>
    <div class="suggestion-item">3️⃣ <strong>Regular tracking:</strong> Teachers must track the student's progress regularly through short tests to ensure a guaranteed final pass.</div>
</div>
""", unsafe_allow_html=True)

    # Summary of inputs used
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('**Inputs used for this prediction:**')
    summary = pd.DataFrame({
        'Feature': ['School Type', 'Mock Exam Result', 'Teacher-to-Student Ratio'],
        'Value': [school_type, mock_result, f'1 : {teacher_ratio}']
    })
    st.table(summary.set_index('Feature'))

    st.markdown(
        f'<div class="model-info">Prediction made using: {best_name}</div>',
        unsafe_allow_html=True
    )
