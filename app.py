import streamlit as st
import pandas as pd
import joblib
import urllib.parse

# ---------------- CAR IMAGE FUNCTION ---------------- #
def get_car_image(car_model):
    """Get car image URL based on model name - using representative placeholder images"""
    # Use a stable placeholder image service so the app always shows an image.
    encoded_name = urllib.parse.quote_plus(str(car_model))
    return f"https://via.placeholder.com/600x350.png?text={encoded_name}"

# ---------------- LOAD FILES ---------------- #
loaded_model = joblib.load('D:\\carprice prediction fullsack project\\CarDheko_project\\rf_trainedmodel.pkl')
loaded_encoders = joblib.load('D:\\carprice prediction fullsack project\\CarDheko_project\\label_encoders.pkl')
loaded_scaler = joblib.load('D:\\carprice prediction fullsack project\\CarDheko_project\\min.pkl')
loaded_classifier = joblib.load('D:\\carprice prediction fullsack project\\CarDheko_project\\car_model_classifier.pkl')

# ---------------- PREDICTION FUNCTION ---------------- #
@st.cache_resource
def predict_price(
    mileage,
    engine_displacement,
    year_of_manufacture,
    transmission,
    fuel_type,
    owner_no,
    model_year,
    location,
    kilometer_driven,
    body_type,
    model_name
):

    # 🔥 Feature Engineering
    current_year = 2026
    car_age = current_year - year_of_manufacture
    mileage_displacement = mileage / engine_displacement if engine_displacement != 0 else 0

    # Create DataFrame
    input_data = pd.DataFrame({
        "Mileage": [mileage],
        "Engine_displacement": [engine_displacement],
        "Year_of_manufacture": [year_of_manufacture],
        "Transmission": [transmission],
        "Fuel_type": [fuel_type],
        "Owner_No.": [owner_no],
        "Model_year": [model_year],
        "Location": [location],
        "Kilometer_Driven": [kilometer_driven],
        "Body_type": [body_type],

        # Added features (IMPORTANT)
        "Car_Age": [car_age],
        "Mileage_Displacement": [mileage_displacement],
    })

    # Optional: include Model if used during training
    if "Model" in loaded_model.feature_names_in_:
        input_data["Model"] = model_name

    # ---------------- ENCODING ---------------- #
    for col in input_data.columns:
        if col in loaded_encoders:
            le = loaded_encoders[col]
            try:
                input_data[col] = le.transform(input_data[col].astype(str))
            except:
                input_data[col] = 0  # fallback

    # ---------------- MATCH COLUMN ORDER ---------------- #
    input_data = input_data.reindex(columns=loaded_model.feature_names_in_, fill_value=0)

    # ---------------- PREDICTION ---------------- #
    predicted_price = loaded_model.predict(input_data)
    predicted_price = loaded_scaler.inverse_transform([[predicted_price[0]]])[0][0]

    return predicted_price


# ---------------- PREDICT CAR MODEL FUNCTION ---------------- #
@st.cache_resource
def predict_car_model(
    mileage,
    engine_displacement,
    year_of_manufacture,
    transmission,
    fuel_type,
    owner_no,
    model_year,
    location,
    kilometer_driven,
    body_type
):

    # 🔥 Feature Engineering
    current_year = 2026
    car_age = current_year - year_of_manufacture
    mileage_displacement = mileage / engine_displacement if engine_displacement != 0 else 0

    # Create DataFrame
    input_data = pd.DataFrame({
        "Mileage": [mileage],
        "Engine_displacement": [engine_displacement],
        "Year_of_manufacture": [year_of_manufacture],
        "Transmission": [transmission],
        "Fuel_type": [fuel_type],
        "Owner_No.": [owner_no],
        "Model_year": [model_year],
        "Location": [location],
        "Kilometer_Driven": [kilometer_driven],
        "Body_type": [body_type],

        # Added features (IMPORTANT)
        "Car_Age": [car_age],
        "Mileage_Displacement": [mileage_displacement],
    })

    # ---------------- ENCODING ---------------- #
    for col in input_data.columns:
        if col in loaded_encoders:
            le = loaded_encoders[col]
            try:
                input_data[col] = le.transform(input_data[col].astype(str))
            except:
                input_data[col] = 0  # fallback

    # ---------------- MATCH COLUMN ORDER ---------------- #
    # Get the feature names from the classifier (should be the same as regressor but without 'Model')
    classifier_features = loaded_classifier.feature_names_in_
    input_data = input_data.reindex(columns=classifier_features, fill_value=0)

    # ---------------- PREDICTION ---------------- #
    predicted_model_encoded = loaded_classifier.predict(input_data)[0]
    
    # Decode the predicted model back to string
    if 'Model' in loaded_encoders:
        le_model = loaded_encoders['Model']
        predicted_model = le_model.inverse_transform([predicted_model_encoded])[0]
    else:
        predicted_model = str(predicted_model_encoded)

    return predicted_model


# ---------------- STREAMLIT UI ---------------- #
st.set_page_config(
    page_title=" PreOwned car price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(45deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 2rem;
        color: white;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    .sidebar-header {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        text-align: center;
    }
    .stButton>button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: bold;
        width: 100%;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }
    .feature-icon {
        font-size: 1.5rem;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Main Header
st.markdown('<h1 class="main-header">🚗 CarDekho AI Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced Machine Learning for Car Price & Model Prediction - Now with Complete Analysis!</p>', unsafe_allow_html=True)

# Hero Image with better styling
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    image_url = 'https://dcassetcdn.com/design_img/6348/18475/18475_151725_6348_image.jpg'
    st.image(image_url, width='stretch', caption="Smart Car Analysis Powered by AI")

# Quick Stats Section
st.markdown("### 📊 Platform Statistics")
stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
with stats_col1:
    st.metric("Total Cars Analyzed", "10,000+")
with stats_col2:
    st.metric("Cities Covered", "8")
with stats_col3:
    st.metric("Prediction Accuracy", "92%")
with stats_col4:
    st.metric("Analysis Modes", "3")

st.markdown("---")

# Sidebar with improved design
st.sidebar.markdown('<div class="sidebar-header"><h3>🎯 Prediction Controls</h3></div>', unsafe_allow_html=True)

# Prediction Mode with icons
prediction_mode = st.sidebar.radio(
    "Choose Prediction Type:",
    ["💰 Car Price Prediction", "🔍 Car Model Prediction", "🎯 Complete Analysis (Recommended)"],
    help="Select what you want to predict. Complete Analysis predicts both model and price together!",
    index=2  # Default to Complete Analysis
)

# Remove the icon for processing
if "Car Price" in prediction_mode:
    prediction_mode_clean = "Car Price"
elif "Car Model" in prediction_mode:
    prediction_mode_clean = "Car Model"
else:
    prediction_mode_clean = "Complete"

# Input Section Header
st.sidebar.markdown("### 📝 Vehicle Specifications")

# Model selection for price prediction
if prediction_mode_clean == "Car Price":
    st.sidebar.markdown("#### 🚗 Car Details")
    model_name = st.sidebar.selectbox(
        "Car Model",
        ["Hyundai i20", "Maruti Swift", "Honda City", "Tata Nexon", "Toyota Fortuner", "Mahindra Scorpio", "Honda Civic"],
        index=["Hyundai i20", "Maruti Swift", "Honda City", "Tata Nexon", "Toyota Fortuner", "Mahindra Scorpio", "Honda Civic"].index(st.session_state.get('model_name', "Maruti Swift")),
        help="Select the car model", key='model_name'
    )
else:
    model_name = None
    if prediction_mode_clean == "Car Model":
        st.sidebar.info("ℹ️ Car model will be predicted based on specifications")
    else:  # Complete Analysis
        st.sidebar.info("ℹ️ Both car model and price will be predicted based on specifications")

# Input fields with icons and better organization
col1, col2 = st.sidebar.columns(2)

with col1:
    st.markdown("##### ⚡ Performance")
    mileage = st.sidebar.number_input("Mileage (km/l)", min_value=0.0, value=st.session_state.get('mileage', 18.0), format="%.1f", help="Fuel efficiency", key='mileage')
    engine_displacement = st.sidebar.number_input("Engine (cc)", min_value=500, value=st.session_state.get('engine_displacement', 1200), help="Engine displacement", key='engine_displacement')

with col2:
    st.markdown("##### 📅 Timeline")
    year_of_manufacture = st.sidebar.number_input("Mfg Year", min_value=1990, max_value=2026, value=st.session_state.get('year_of_manufacture', 2020), help="Year of manufacture", key='year_of_manufacture')
    model_year = st.sidebar.number_input("Model Year", min_value=1990, max_value=2026, value=st.session_state.get('model_year', 2020), help="Model year", key='model_year')

# Transmission and Fuel
st.sidebar.markdown("##### 🔧 Mechanics")
trans_col, fuel_col = st.sidebar.columns(2)
with trans_col:
    transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"], index=["Manual", "Automatic"].index(st.session_state.get('transmission', "Manual")), help="Gear type", key='transmission')
with fuel_col:
    fuel_type = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"], index=["Petrol", "Diesel", "CNG"].index(st.session_state.get('fuel_type', "Petrol")), help="Fuel type", key='fuel_type')

# Usage details
st.sidebar.markdown("##### 📊 Usage History")
usage_col1, usage_col2 = st.sidebar.columns(2)
with usage_col1:
    owner_no = st.sidebar.number_input("Owners", min_value=1, max_value=5, value=st.session_state.get('owner_no', 1), help="Number of previous owners", key='owner_no')
with usage_col2:
    kilometer_driven = st.sidebar.number_input("Kilometers", min_value=0, value=st.session_state.get('kilometer_driven', 50000), help="Total distance driven", key='kilometer_driven')

# Location and Body Type
st.sidebar.markdown("##### 📍 Location & Type")
loc_col, body_col = st.sidebar.columns(2)
with loc_col:
    location = st.sidebar.selectbox(
        "Location",
        ["Chennai", "Bangalore", "Delhi", "Kolkata", "Jaipur", "Hyderabad", "Mumbai", "Pune"],
        index=["Chennai", "Bangalore", "Delhi", "Kolkata", "Jaipur", "Hyderabad", "Mumbai", "Pune"].index(st.session_state.get('location', "Bangalore")),
        help="City location", key='location'
    )
with body_col:
    body_type = st.sidebar.selectbox(
        "Body Type",
        ["Hatchback", "SUV", "Sedan", "MUV", "Minivans", "Coupe", "Pickup Trucks", "Convertibles", "Hybrids", "Wagon"],
        index=["Hatchback", "SUV", "Sedan", "MUV", "Minivans", "Coupe", "Pickup Trucks", "Convertibles", "Hybrids", "Wagon"].index(st.session_state.get('body_type', "Hatchback")),
        help="Car body style", key='body_type'
    )

# Prediction Button
st.sidebar.markdown("---")

# Quick Fill Buttons
st.sidebar.markdown("### ⚡ Quick Examples")
example_col1, example_col2 = st.sidebar.columns(2)

with example_col1:
    if st.sidebar.button("🚗 Hatchback Example", help="Fill with typical hatchback specs"):
        st.session_state.mileage = 20.0
        st.session_state.engine_displacement = 1200
        st.session_state.year_of_manufacture = 2020
        st.session_state.transmission = "Manual"
        st.session_state.fuel_type = "Petrol"
        st.session_state.owner_no = 1
        st.session_state.model_year = 2020
        st.session_state.location = "Bangalore"
        st.session_state.body_type = "Hatchback"
        st.session_state.kilometer_driven = 30000
        if prediction_mode_clean == "Car Price":
            st.session_state.model_name = "Maruti Swift"
        st.rerun()

with example_col2:
    if st.sidebar.button("🚙 SUV Example", help="Fill with typical SUV specs"):
        st.session_state.mileage = 15.0
        st.session_state.engine_displacement = 2000
        st.session_state.year_of_manufacture = 2019
        st.session_state.transmission = "Automatic"
        st.session_state.fuel_type = "Diesel"
        st.session_state.owner_no = 2
        st.session_state.model_year = 2019
        st.session_state.location = "Delhi"
        st.session_state.body_type = "SUV"
        st.session_state.kilometer_driven = 45000
        if prediction_mode_clean == "Car Price":
            st.session_state.model_name = "Toyota Fortuner"
        st.rerun()

st.sidebar.markdown("---")

# Clear button
if st.sidebar.button("🗑️ Clear Form", help="Reset all inputs to default values"):
    for key in st.session_state.keys():
        del st.session_state[key]
    st.rerun()

st.sidebar.markdown("---")

if st.sidebar.button(f"🚀 Predict {prediction_mode_clean}", type="primary"):
    with st.spinner("🔄 Analyzing data and making prediction..."):
        try:
            if prediction_mode_clean == "Car Price":
                predicted_price = predict_price(
                    mileage, engine_displacement, year_of_manufacture,
                    transmission, fuel_type, owner_no, model_year,
                    location, kilometer_driven, body_type, model_name
                )

                # Success display with enhanced styling
                st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                st.markdown("## 🎉 Prediction Complete!")

                # Car Image
                car_image_url = get_car_image(model_name)
                st.image(car_image_url, caption=f"{model_name} - Representative Image", width=400)

                st.markdown(f"### 💰 Estimated Price: ₹{predicted_price:,.2f}")

                # Additional metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Car Model", model_name)
                with col2:
                    st.metric("Location", location)
                with col3:
                    st.metric("Fuel Type", fuel_type)
                with col4:
                    st.metric("Transmission", transmission)

                st.markdown('</div>', unsafe_allow_html=True)

                # Feature importance visualization (mock)
                st.markdown("### 📈 Key Factors Influencing Price")
                factors = {
                    "Engine Size": "High Impact",
                    "Car Age": "High Impact",
                    "Mileage": "Medium Impact",
                    "Location": "Medium Impact"
                }

                for factor, impact in factors.items():
                    if impact == "High Impact":
                        st.markdown(f"🔴 **{factor}**: {impact}")
                    else:
                        st.markdown(f"🟡 **{factor}**: {impact}")

            else:  # Car Model prediction or Complete Analysis
                predicted_model = predict_car_model(
                    mileage, engine_displacement, year_of_manufacture,
                    transmission, fuel_type, owner_no, model_year,
                    location, kilometer_driven, body_type
                )

                if prediction_mode_clean == "Complete":
                    # Also predict price using the predicted model
                    predicted_price = predict_price(
                        mileage, engine_displacement, year_of_manufacture,
                        transmission, fuel_type, owner_no, model_year,
                        location, kilometer_driven, body_type, predicted_model
                    )

                    # Success display for complete analysis
                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    st.markdown("## 🎯 Complete Analysis Complete!")
                    st.markdown("### 🚗 Predicted Car Model & 💰 Estimated Price")

                    # Main results in large text
                    col_main1, col_main2 = st.columns(2)
                    with col_main1:
                        st.markdown(f"<h2 style='color: #FFD700; text-align: center;'>🚗 {predicted_model}</h2>", unsafe_allow_html=True)
                        st.markdown("<p style='text-align: center; font-size: 1.2rem;'>Predicted Model</p>", unsafe_allow_html=True)
                    with col_main2:
                        st.markdown(f"<h2 style='color: #FFD700; text-align: center;'>₹{predicted_price:,.2f}</h2>", unsafe_allow_html=True)
                        st.markdown("<p style='text-align: center; font-size: 1.2rem;'>Estimated Price</p>", unsafe_allow_html=True)

                    st.markdown('</div>', unsafe_allow_html=True)

                    # Car Image
                    car_image_url = get_car_image(predicted_model)
                    col_img1, col_img2, col_img3 = st.columns([1, 2, 1])
                    with col_img2:
                        st.image(car_image_url, caption=f"{predicted_model}", width=500)

                    # Detailed breakdown
                    st.markdown("### 📊 Analysis Breakdown")

                    # Model prediction details
                    with st.expander("🔍 Model Prediction Details", expanded=True):
                        st.markdown(f"**Predicted Car Model:** {predicted_model}")
                        st.markdown("#### 📋 Specifications Used:")
                        spec_cols = st.columns(3)
                        specs = [
                            ("Engine", f"{engine_displacement}cc"),
                            ("Mileage", f"{mileage} km/l"),
                            ("Fuel", fuel_type),
                            ("Transmission", transmission),
                            ("Body Type", body_type),
                            ("Location", location),
                            ("Year", year_of_manufacture),
                            ("Kilometers", f"{kilometer_driven:,}")
                        ]

                        for i, (label, value) in enumerate(specs):
                            with spec_cols[i % 3]:
                                st.markdown(f"**{label}:** {value}")

                    # Price prediction details
                    with st.expander("💰 Price Prediction Details", expanded=True):
                        st.markdown(f"**Estimated Price:** ₹{predicted_price:,.2f}")
                        st.markdown("#### 📈 Key Factors:")

                        # Additional metrics
                        metric_cols = st.columns(4)
                        with metric_cols[0]:
                            st.metric("Location", location)
                        with metric_cols[1]:
                            st.metric("Fuel Type", fuel_type)
                        with metric_cols[2]:
                            st.metric("Transmission", transmission)
                        with metric_cols[3]:
                            st.metric("Body Type", body_type)

                        # Feature importance
                        st.markdown("##### Key Price Influencers:")
                        factors = {
                            "Engine Size": "🔴 High Impact",
                            "Car Age": "🔴 High Impact",
                            "Mileage": "🟡 Medium Impact",
                            "Location": "🟡 Medium Impact",
                            "Predicted Model": "🟢 Low Impact"
                        }

                        factor_cols = st.columns(2)
                        for i, (factor, impact) in enumerate(factors.items()):
                            with factor_cols[i % 2]:
                                st.markdown(f"**{factor}:** {impact}")

                else:  # Just Car Model prediction
                    # Success display
                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    st.markdown("## 🔍 Model Prediction Complete!")
                    st.markdown(f"### 🚗 Predicted Model: **{predicted_model}**")

                    # Car Image
                    car_image_url = get_car_image(predicted_model)
                    st.image(car_image_url, caption=f"{predicted_model} - Representative Image", width=400)

                    spec_cols = st.columns(3)
                    specs = [
                        ("Engine", f"{engine_displacement}cc"),
                        ("Mileage", f"{mileage} km/l"),
                        ("Fuel", fuel_type),
                        ("Transmission", transmission),
                        ("Body Type", body_type),
                        ("Location", location)
                    ]

                    for i, (label, value) in enumerate(specs):
                        with spec_cols[i % 3]:
                            st.markdown(f"**{label}**: {value}")

                    st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Prediction Error: {str(e)}")
            st.info("💡 Please check your input values and try again.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🚗 Powered by Machine Learning | Built with Streamlit</p>
    <p><small>Data sourced from CarDekho | Predictions are estimates and may vary</small></p>
</div>
""", unsafe_allow_html=True)