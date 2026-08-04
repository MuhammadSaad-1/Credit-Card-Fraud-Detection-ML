import sys
from pathlib import Path
import datetime
import pandas as pd
import streamlit as st

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.model_loader import load_serialized_assets
from src.predict import predict_transaction

# Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection Portal",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1D4ED8;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.6rem 1rem;
        border-radius: 0.5rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1E40AF;
        color: white;
    }
    .result-box-fraud {
        background-color: #FEE2E2;
        border-left: 6px solid #DC2626;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
    }
    .result-box-legit {
        background-color: #D1FAE5;
        border-left: 6px solid #059669;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load serialized model & assets with Streamlit caching
@st.cache_resource
def get_model_assets():
    models_dir = PROJECT_ROOT / "models"
    return load_serialized_assets(str(models_dir))

try:
    assets = get_model_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    load_error_msg = str(e)

# Preset Locations dictionary for user convenience (City -> Coordinates)
PRESET_CITIES = {
    "New York, NY (USA)": (40.7128, -74.0060),
    "Los Angeles, CA (USA)": (34.0522, -118.2437),
    "Chicago, IL (USA)": (41.8781, -87.6298),
    "Houston, TX (USA)": (29.7604, -95.3698),
    "Miami, FL (USA)": (25.7617, -80.1918),
    "London (UK / International)": (51.5074, -0.1278),
    "Toronto (Canada / International)": (43.6532, -79.3832),
    "Tokyo (Japan / International)": (35.6762, 139.6503),
    "Sydney (Australia / International)": (-33.8688, 151.2093),
    "Custom / Other Location": (40.0, -80.0)
}

CATEGORIES = [
    'gas_transport', 'grocery_pos', 'shopping_net', 'shopping_pos',
    'food_dining', 'personal_care', 'entertainment', 'health_fitness',
    'travel', 'kids_pets', 'home', 'misc_pos', 'misc_net', 'grocery_net',
    'Other / Unlisted Category'
]

STATES = [
    'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
    'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
    'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
    'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
    'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY', 'DC',
    'International / Outside US'
]

# Header
st.markdown('<div class="main-header">💳 Credit Card Transaction Fraud Checker</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-time Machine Learning Detection Portal</div>', unsafe_allow_html=True)

if not assets_loaded:
    st.error("⚠️ Model artifacts not found!")
    st.info("Please run `python app/train_and_save.py` first to train and save the machine learning model.")
    st.stop()

# Form Layout
with st.form("fraud_detection_form"):
    st.subheader("📋 Enter Transaction Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        amt = st.number_input("Transaction Amount ($)", min_value=0.01, max_value=50000.0, value=75.50, step=5.0)
        gender = st.selectbox("Cardholder Gender", options=["F", "M"])
        dob = st.date_input("Cardholder Date of Birth", value=datetime.date(1985, 6, 15), min_value=datetime.date(1920, 1, 1), max_value=datetime.date(2010, 1, 1))

    with col2:
        trans_date = st.date_input("Transaction Date", value=datetime.date.today())
        trans_time = st.time_input("Transaction Time", value=datetime.time(14, 30))
        category = st.selectbox("Merchant Category", options=CATEGORIES)

    with col3:
        state = st.selectbox("Cardholder State / Region", options=STATES)
        sender_city = st.selectbox("Cardholder City / Location", options=list(PRESET_CITIES.keys()))
        merch_city = st.selectbox("Merchant City / Location", options=list(PRESET_CITIES.keys()), index=0)

    # Optional Expandable Custom Coordinates
    with st.expander("📍 Advanced Coordinates (Optional / Auto-filled from City selection)"):
        c1, c2, c3, c4 = st.columns(4)
        default_lat, default_long = PRESET_CITIES[sender_city]
        default_m_lat, default_m_long = PRESET_CITIES[merch_city]

        card_lat = c1.number_input("Cardholder Lat", value=float(default_lat), format="%.4f")
        card_long = c2.number_input("Cardholder Long", value=float(default_long), format="%.4f")
        merch_lat = c3.number_input("Merchant Lat", value=float(default_m_lat), format="%.4f")
        merch_long = c4.number_input("Merchant Long", value=float(default_m_long), format="%.4f")

    submit_button = st.form_submit_button("🔍 Analyze Transaction for Fraud")

# On Submit Action
if submit_button:
    # Combine date and time
    trans_datetime_str = f"{trans_date} {trans_time.strftime('%H:%M:%S')}"
    dob_str = f"{dob}"

    # Build raw input payload
    raw_input = {
        'amt': float(amt),
        'gender': gender,
        'category': category if category != 'Other / Unlisted Category' else 'misc_pos',
        'state': state if state != 'International / Outside US' else 'Other',
        'trans_date_trans_time': trans_datetime_str,
        'dob': dob_str,
        'lat': float(card_lat),
        'long': float(card_long),
        'merch_lat': float(merch_lat),
        'merch_long': float(merch_long),
        'job': 'general',
        'merchant': 'general_merchant'
    }

    # Run Prediction Pipeline
    with st.spinner("Processing transaction with Random Forest Model..."):
        result = predict_transaction(raw_input, assets)

    st.markdown("---")
    st.subheader("📊 Analysis Result")

    if result['prediction'] == 1:
        st.markdown(f"""
            <div class="result-box-fraud">
                <h2 style="color: #991B1B; margin:0;">🚨 FRAUDULENT TRANSACTION DETECTED</h2>
                <p style="font-size: 1.2rem; color: #7F1D1D; margin-top: 0.5rem;">
                    <strong>Confidence Score:</strong> {result['confidence_percentage']}% Probability of Fraud
                </p>
                <p style="color: #991B1B;">
                    <strong>Action Required:</strong> Immediate verification with cardholder required. Transaction flagged for manual review or decline.
                </p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="result-box-legit">
                <h2 style="color: #065F46; margin:0;">✅ LEGITIMATE TRANSACTION</h2>
                <p style="font-size: 1.2rem; color: #064E3B; margin-top: 0.5rem;">
                    <strong>Confidence Score:</strong> {result['confidence_percentage']}% Probability of Legitimate Activity
                </p>
                <p style="color: #065F46;">
                    Transaction cleared safety thresholds and exhibits normal activity patterns.
                </p>
            </div>
        """, unsafe_allow_html=True)

    # Feature Breakdown
    with st.expander("🔎 View Model Risk Indicators & Extracted Features"):
        hour = trans_time.hour
        is_night = "Yes (High Risk Window 10 PM - 5 AM)" if (hour >= 22 or hour <= 5) else "No (Daytime)"
        is_weekend = "Yes" if trans_date.weekday() >= 5 else "No"
        
        feat_col1, feat_col2, feat_col3 = st.columns(3)
        feat_col1.metric("Transaction Hour", f"{hour}:00 ({is_night})")
        feat_col2.metric("Weekend Activity", is_weekend)
        feat_col3.metric("Category Risk Score", f"{assets['category_risk_info']['risk_map'].get(category, assets['category_risk_info']['global_default']):.4f}")
