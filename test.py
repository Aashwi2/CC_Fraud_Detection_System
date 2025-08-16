import streamlit as st 
import pandas as pd 
import joblib 
import lightgbm as lgb  
from geopy.distance import geodesic 

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    /* Main background and container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    /* Title styling */
    .main-title {
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    /* Card container */
    .card {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
        margin: 1rem 0;
    }
    
    /* Section headers */
    .section-header {
        color: #2c3e50;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
        display: inline-block;
    }
    
    /* Input styling */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e0e6ed;
        padding: 0.5rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #3498db;
        box-shadow: 0 0 10px rgba(52, 152, 219, 0.3);
    }
    
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e0e6ed;
        transition: all 0.3s ease;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #3498db;
        box-shadow: 0 0 10px rgba(52, 152, 219, 0.3);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        width: 100%;
        margin-top: 1rem;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    
    /* Result styling */
    .result-box {
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
        animation: fadeIn 0.5s ease-in;
    }
    
    .legitimate {
        background: linear-gradient(45deg, #2ecc71, #27ae60);
        color: white;
        box-shadow: 0 4px 15px rgba(46, 204, 113, 0.3);
    }
    
    .fraudulent {
        background: linear-gradient(45deg, #e74c3c, #c0392b);
        color: white;
        box-shadow: 0 4px 15px rgba(231, 76, 60, 0.3);
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Icon styling */
    .icon {
        font-size: 2rem;
        margin-right: 0.5rem;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Load models (keeping original logic)
model = joblib.load("lightgbm_fraud_model_v1.jb") 
encoder = joblib.load("label_encoders_fraud_v1.jb") 

def haversine(lat1, lon1, lat2, lon2): 
    return geodesic((lat1, lon1),(lat2,lon2)).km 

# Main title with enhanced styling
st.markdown('<h1 class="main-title">🔒 CREDIT CARD FRAUD DETECTION SYSTEM</h1>', unsafe_allow_html=True)

# Create main container
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    
    st.markdown("### 📝 Enter Transaction Details Below")
    st.markdown("---")
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<p class="section-header">🏪 Transaction Information</p>', unsafe_allow_html=True)
        merchant = st.text_input("🏢 Merchant Name", placeholder="Enter merchant name")
        category = st.text_input("📂 Category", placeholder="Enter transaction category")
        amt = st.number_input("💰 Transaction Amount ($)", min_value=0.0, format="%.2f")
        cc_num = st.text_input("💳 Credit Card Number", placeholder="Enter card number", type="password")
        
        st.markdown('<p class="section-header">🕐 Time Information</p>', unsafe_allow_html=True)
        hour = st.slider("⏰ Transaction Hour", 0, 23, 12)
        day = st.slider("📅 Transaction Day", 1, 31, 15)
        month = st.slider("📆 Transaction Month", 1, 12, 6)
    
    with col2:
        st.markdown('<p class="section-header">📍 Location Information</p>', unsafe_allow_html=True)
        lat = st.number_input("🌍 Your Latitude", format="%.6f", help="Your current latitude coordinates")
        long = st.number_input("🌍 Your Longitude", format="%.6f", help="Your current longitude coordinates")
        merch_lat = st.number_input("🏪 Merchant Latitude", format="%.6f", help="Merchant's latitude coordinates")
        merch_long = st.number_input("🏪 Merchant Longitude", format="%.6f", help="Merchant's longitude coordinates")
        
        st.markdown('<p class="section-header">👤 Personal Information</p>', unsafe_allow_html=True)
        gender = st.selectbox("⚧ Gender", ["Male", "Female"])
        
        # Display calculated distance
        if lat and long and merch_lat and merch_long:
            distance = haversine(lat, long, merch_lat, merch_long)
            st.info(f"📏 **Calculated Distance:** {distance:.2f} km")
    
    st.markdown("---")
    
    # Center the button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        check_fraud = st.button("🔍 CHECK FOR FRAUD")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Process fraud detection (keeping original logic)
if check_fraud:
    if merchant and category and cc_num:
        # Calculate distance
        distance = haversine(lat, long, merch_lat, merch_long)
        
        # Create input data (original logic preserved)
        input_data = pd.DataFrame([[merchant, category, amt, distance, hour, day, month, gender, cc_num]], 
                                  columns=['merchant', 'category', 'amt', 'distance', 'hour', 'day', 'month', 'gender', 'cc_num']) 
         
        categorical_col = ['merchant', 'category', 'gender'] 
        for col in categorical_col: 
            try: 
                input_data[col] = encoder[col].transform(input_data[col]) 
            except ValueError: 
                input_data[col] = -1 
 
        input_data['cc_num'] = input_data['cc_num'].apply(lambda x: hash(x) % (10 ** 2)) 
        prediction = model.predict(input_data)[0] 
        result = "Fraudulent Transaction" if prediction == 1 else "Legitimate Transaction"
        
        # Display result with enhanced styling
        if prediction == 1:
            st.markdown(f'''
            <div class="result-box fraudulent">
                <span class="icon">⚠️</span>
                ALERT: {result}
            </div>
            ''', unsafe_allow_html=True)
            st.error("🚨 This transaction has been flagged as potentially fraudulent. Please verify the transaction details.")
        else:
            st.markdown(f'''
            <div class="result-box legitimate">
                <span class="icon">✅</span>
                VERIFIED: {result}
            </div>
            ''', unsafe_allow_html=True)
            st.success("✅ This transaction appears to be legitimate and safe to proceed.")
    else:
        st.markdown("""
        <div style="
            background: linear-gradient(45deg, #ff6b6b, #feca57);
            color: white;
            padding: 1rem;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            margin: 1rem 0;
        ">
            ⚠️ Please fill in all required fields: Merchant Name, Category, and Credit Card Number
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; font-size: 0.9rem; margin-top: 2rem;">
    🔒 Secure Fraud Detection System | Powered by Machine Learning
</div>
""", unsafe_allow_html=True)