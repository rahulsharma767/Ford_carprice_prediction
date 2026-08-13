import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
import uuid


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Ford Vehicle Assessment",
    page_icon="🚗",
    layout="wide"
)


# =========================================================
# LOAD MODEL
# =========================================================

try:
    model_data = joblib.load("model.joblib")
    model = model_data["model"]

except Exception as e:
    st.error("Unable to load model.joblib")
    st.exception(e)
    st.stop()


# =========================================================
# LOAD DATASET
# =========================================================

try:
    df_original = pd.read_csv("ford.csv")

except Exception as e:
    st.error("Unable to load ford.csv")
    st.exception(e)
    st.stop()


# =========================================================
# PREPARE LABEL ENCODING
# =========================================================

df = df_original.copy()

categorical_columns = [
    "model",
    "transmission",
    "fuelType"
]

encoders = {}

for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(df[column])

    encoders[column] = encoder


# =========================================================
# FEATURES
# =========================================================

feature_columns = [
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize",
    "model",
    "transmission",
    "fuelType"
]


# =========================================================
# SCALER
# =========================================================

scaler = StandardScaler()

scaler.fit(df[feature_columns])


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🚗 FORD")

    st.caption("Vehicle Assessment Portal")

    st.divider()

    assessment_type = st.selectbox(
        "Assessment Type",
        [
            "Vehicle Valuation",
            "Insurance Review",
            "Policy Renewal"
        ]
    )

    st.divider()

    st.info(
        "Use this portal to estimate the market "
        "value of a Ford vehicle using Machine Learning."
    )

    st.divider()

    st.caption("Machine Learning Assessment")


# =========================================================
# MAIN HEADER
# =========================================================

st.title("🚗 Ford Vehicle Assessment")

st.subheader(
    "Vehicle Valuation & Insurance Assessment Portal"
)

st.write(
    "Enter customer and vehicle information to generate "
    "an AI-powered vehicle valuation."
)

st.divider()


# =========================================================
# CUSTOMER INFORMATION
# =========================================================

st.header("👤 Customer Information")

customer_col1, customer_col2, customer_col3 = st.columns(3)

with customer_col1:

    customer_name = st.text_input(
        "Customer Name",
        placeholder="Enter full name"
    )

with customer_col2:

    email = st.text_input(
        "Email",
        placeholder="customer@email.com"
    )

with customer_col3:

    phone = st.text_input(
        "Phone Number",
        placeholder="+91 XXXXX XXXXX"
    )


st.divider()


# =========================================================
# VEHICLE INFORMATION
# =========================================================

st.header("🚘 Vehicle Information")

col1, col2, col3 = st.columns(3)

with col1:

    car_model = st.selectbox(
        "Ford Model",
        sorted(df_original["model"].unique())
    )

with col2:

    year = st.number_input(
        "Manufacturing Year",
        min_value=int(df_original["year"].min()),
        max_value=int(df_original["year"].max()),
        value=2018,
        step=1
    )

with col3:

    transmission = st.selectbox(
        "Transmission",
        sorted(df_original["transmission"].unique())
    )


col4, col5, col6 = st.columns(3)

with col4:

    mileage = st.number_input(
        "Mileage (miles)",
        min_value=int(df_original["mileage"].min()),
        max_value=int(df_original["mileage"].max()),
        value=20000,
        step=500
    )

with col5:

    fuel_type = st.selectbox(
        "Fuel Type",
        sorted(df_original["fuelType"].unique())
    )

with col6:

    engine_size = st.number_input(
        "Engine Size",
        min_value=float(df_original["engineSize"].min()),
        max_value=float(df_original["engineSize"].max()),
        value=1.2,
        step=0.1
    )


col7, col8 = st.columns(2)

with col7:

    tax = st.number_input(
        "Vehicle Tax",
        min_value=int(df_original["tax"].min()),
        max_value=int(df_original["tax"].max()),
        value=150,
        step=1
    )

with col8:

    mpg = st.number_input(
        "MPG",
        min_value=float(df_original["mpg"].min()),
        max_value=float(df_original["mpg"].max()),
        value=50.0,
        step=0.1
    )


st.divider()


# =========================================================
# INSURANCE INFORMATION
# =========================================================

st.header("🛡️ Insurance Information")

insurance_col1, insurance_col2 = st.columns(2)

with insurance_col1:

    coverage = st.selectbox(
        "Coverage Type",
        [
            "Comprehensive",
            "Third Party",
            "Collision Coverage"
        ]
    )

with insurance_col2:

    policy_duration = st.selectbox(
        "Policy Duration",
        [
            "1 Year",
            "2 Years",
            "3 Years"
        ]
    )


st.divider()


# =========================================================
# ASSESS BUTTON
# =========================================================

st.header("📊 Vehicle Assessment")

if st.button(
    "🔍 Assess Vehicle",
    use_container_width=True
):

    # -----------------------------------------------------
    # Encode categorical values
    # -----------------------------------------------------

    model_encoded = encoders["model"].transform(
        [car_model]
    )[0]

    transmission_encoded = encoders["transmission"].transform(
        [transmission]
    )[0]

    fuel_encoded = encoders["fuelType"].transform(
        [fuel_type]
    )[0]


    # -----------------------------------------------------
    # Create input dataframe
    # -----------------------------------------------------

    input_data = pd.DataFrame({

        "year": [year],

        "mileage": [mileage],

        "tax": [tax],

        "mpg": [mpg],

        "engineSize": [engine_size],

        "model": [model_encoded],

        "transmission": [transmission_encoded],

        "fuelType": [fuel_encoded]

    })


    # -----------------------------------------------------
    # Scale input
    # -----------------------------------------------------

    input_scaled = scaler.transform(
        input_data[feature_columns]
    )


    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    prediction = model.predict(input_scaled)[0]


    # -----------------------------------------------------
    # Assessment ID
    # -----------------------------------------------------

    assessment_id = (
        "FORD-"
        + str(uuid.uuid4())[:8].upper()
    )


    # =====================================================
    # RESULT
    # =====================================================

    st.success(
        "✅ Vehicle assessment completed successfully!"
    )

    st.divider()

    st.subheader("💰 Estimated Vehicle Value")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Estimated Market Value",
            f"£{prediction:,.2f}"
        )

    with result_col2:

        st.metric(
            "Vehicle",
            car_model
        )

    with result_col3:

        st.metric(
            "Assessment ID",
            assessment_id
        )


    st.divider()


    # =====================================================
    # VEHICLE SUMMARY
    # =====================================================

    st.subheader("📋 Vehicle Summary")

    summary1, summary2, summary3, summary4 = st.columns(4)

    with summary1:

        st.write("**Model**")
        st.write(car_model)

    with summary2:

        st.write("**Year**")
        st.write(year)

    with summary3:

        st.write("**Mileage**")
        st.write(f"{mileage:,} miles")

    with summary4:

        st.write("**Fuel Type**")
        st.write(fuel_type)


    summary5, summary6, summary7, summary8 = st.columns(4)

    with summary5:

        st.write("**Transmission**")
        st.write(transmission)

    with summary6:

        st.write("**Engine Size**")
        st.write(engine_size)

    with summary7:

        st.write("**Tax**")
        st.write(tax)

    with summary8:

        st.write("**MPG**")
        st.write(mpg)


    st.divider()


    # =====================================================
    # INSURANCE SUMMARY
    # =====================================================

    st.subheader("🛡️ Insurance Assessment")

    insurance1, insurance2, insurance3 = st.columns(3)

    with insurance1:

        st.write("**Coverage Type**")
        st.write(coverage)

    with insurance2:

        st.write("**Policy Duration**")
        st.write(policy_duration)

    with insurance3:

        st.write("**Assessment Type**")
        st.write(assessment_type)


    st.info(
        "The Machine Learning model estimates the vehicle's "
        "market value from historical Ford vehicle data. "
        "This value can support an insurance assessment but "
        "is not an official insurance premium quotation."
    )


    # =====================================================
    # CUSTOMER SUMMARY
    # =====================================================

    st.divider()

    st.subheader("👤 Customer Summary")

    if customer_name:
        st.write("**Customer:**", customer_name)

    if email:
        st.write("**Email:**", email)

    if phone:
        st.write("**Phone:**", phone)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Ford Vehicle Assessment Portal | "
    "Machine Learning Based Vehicle Valuation"
)

st.caption(
    "Student Machine Learning Project • "
    "Estimated values are generated by the trained ML model."
)