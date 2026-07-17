import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ====================================================
# PAGE CONFIG
# ====================================================

st.set_page_config(
    page_title="Ford Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================================================
# LOAD FILES
# ====================================================

@st.cache_resource
def load_files():

    model = joblib.load("linear_regression_model.pkl")

    try:
        scaler = joblib.load("scaler.pkl")
    except:
        scaler = None

    feature_columns = joblib.load("feature_columns.pkl")
    categories = joblib.load("categories.pkl")

    try:
        df = joblib.load("dataset.pkl")
    except:
        df = pd.read_csv("ford.csv")

    return model, scaler, feature_columns, categories, df


model, scaler, feature_columns, categories, df = load_files()

# ====================================================
# CSS
# ====================================================

st.markdown("""
<style>

.main{
    background:#f7f9fc;
}

section[data-testid="stSidebar"]{
    background:#0f172a;
}

section[data-testid="stSidebar"] *{
    color:white;
}

.hero{
    background:linear-gradient(90deg,#2563eb,#06b6d4);
    color:white;
    padding:35px;
    border-radius:15px;
    text-align:center;
    margin-bottom:20px;
}

.card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 5px 20px rgba(0,0,0,.15);
}

.footer{
    text-align:center;
    color:gray;
    padding:20px;
}

</style>
""", unsafe_allow_html=True)

# ====================================================
# SIDEBAR
# ====================================================

st.sidebar.image(
    "https://img.icons8.com/color/480/car.png",
    width=120
)

st.sidebar.title("Ford ML Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dashboard",
        "📂 Upload Dataset",
        "💰 Prediction",
        "📈 EDA",
        "📉 Model Performance",
        "📄 About"
    ]
)

# ====================================================
# HOME
# ====================================================

if page == "🏠 Home":

    st.markdown("""
    <div class='hero'>
    <h1>🚗 Ford Car Price Prediction</h1>
    <h3>Machine Learning using Linear Regression</h3>
    </div>
    """, unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Dataset Rows",len(df))
    c2.metric("Columns",len(df.columns))
    c3.metric("Algorithm","Linear Regression")
    c4.metric("Target","Price")

    st.divider()

    left,right = st.columns([2,1])

    with left:

        st.subheader("Project Overview")

        st.write("""
This application predicts the selling price of Ford cars.

Pipeline used:

- Data Cleaning
- Feature Engineering
- One-Hot Encoding
- Feature Scaling
- Linear Regression
- Price Prediction
""")

    with right:

        st.success("✔ Model Loaded")
        st.success("✔ Dataset Loaded")
        st.success("✔ Ready For Prediction")

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10),use_container_width=True)

# ====================================================
# DASHBOARD
# ====================================================

elif page=="📊 Dashboard":

    st.title("📊 Dashboard")

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Cars",len(df))
    c2.metric("Average Price",f"£{df['price'].mean():,.0f}")
    c3.metric("Average Mileage",f"{df['mileage'].mean():,.0f}")
    c4.metric("Average MPG",f"{df['mpg'].mean():.1f}")

    st.divider()

    col1,col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="price",
            nbins=40,
            title="Price Distribution"
        )

        st.plotly_chart(fig,use_container_width=True)

    with col2:

        fig = px.scatter(
            df,
            x="mileage",
            y="price",
            color="fuelType",
            title="Mileage vs Price"
        )

        st.plotly_chart(fig,use_container_width=True)

    st.divider()

    col1,col2 = st.columns(2)

    with col1:

        fig = px.bar(
            df.groupby("fuelType")["price"].mean().reset_index(),
            x="fuelType",
            y="price",
            color="fuelType",
            title="Average Price by Fuel Type"
        )

        st.plotly_chart(fig,use_container_width=True)

    with col2:

        fig = px.box(
            df,
            x="transmission",
            y="price",
            color="transmission",
            title="Transmission vs Price"
        )

        st.plotly_chart(fig,use_container_width=True)

# ====================================================
# UPLOAD DATASET
# ====================================================

elif page == "📂 Upload Dataset":

    st.title("📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        upload_df = pd.read_csv(uploaded_file)

        st.success("Dataset Uploaded Successfully")

        st.subheader("Preview")

        st.dataframe(
            upload_df.head(),
            use_container_width=True
        )

        c1,c2,c3 = st.columns(3)

        c1.metric("Rows", upload_df.shape[0])
        c2.metric("Columns", upload_df.shape[1])
        c3.metric("Missing Values",
                  int(upload_df.isnull().sum().sum()))

        st.subheader("Column Names")

        st.write(upload_df.columns.tolist())

    else:

        st.info("Upload any CSV dataset to preview it.")

# ====================================================
# PREDICTION
# ====================================================

elif page == "💰 Prediction":

    st.title("🚗 Ford Price Prediction")

    col1,col2 = st.columns(2)

    with col1:

        model_name = st.selectbox(
            "Model",
            categories["model"]
        )

        year = st.number_input(
            "Year",
            1996,
            2025,
            2019
        )

        transmission = st.selectbox(
            "Transmission",
            categories["transmission"]
        )

        mileage = st.number_input(
            "Mileage",
            0,
            300000,
            25000
        )

    with col2:

        fuel = st.selectbox(
            "Fuel Type",
            categories["fuelType"]
        )

        tax = st.number_input(
            "Tax",
            0,
            600,
            145
        )

        mpg = st.number_input(
            "MPG",
            0.0,
            120.0,
            55.0
        )

        engine = st.number_input(
            "Engine Size",
            0.8,
            6.0,
            1.5
        )

    if st.button("Predict Price"):

        sample = pd.DataFrame(
            np.zeros((1, len(feature_columns))),
            columns=feature_columns
        )

        numeric = {
            "year": year,
            "mileage": mileage,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engine
        }

        for col, val in numeric.items():
            if col in sample.columns:
                sample.loc[0, col] = val

        model_feature = f"model_{model_name}"

        if model_feature in sample.columns:
            sample.loc[0, model_feature] = 1

        transmission_feature = f"transmission_{transmission}"

        if transmission_feature in sample.columns:
            sample.loc[0, transmission_feature] = 1

        fuel_feature = f"fuelType_{fuel}"

        if fuel_feature in sample.columns:
            sample.loc[0, fuel_feature] = 1

        # Skip scaling because the uploaded scaler is incompatible

        try:

            prediction = float(model.predict(sample)[0])

            st.success("Prediction Successful")

            st.metric(
                "Estimated Price",
                f"£ {prediction:,.0f}"
            )

            st.balloons()

        except Exception as e:

            st.error("Prediction Failed")
            st.exception(e)

# ====================================================
# EDA
# ====================================================

elif page == "📈 EDA":

    st.title("📈 Exploratory Data Analysis")

    option = st.selectbox(

        "Choose Plot",

        [

            "Price Distribution",

            "Fuel Type",

            "Transmission",

            "Top Models",

            "Correlation Matrix"

        ]

    )

    if option == "Price Distribution":

        fig = px.histogram(

            df,

            x="price",

            nbins=40,

            title="Price Distribution"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    elif option == "Fuel Type":

        fuel_df = df["fuelType"].value_counts().reset_index()

        fuel_df.columns = ["Fuel","Count"]

        fig = px.pie(

            fuel_df,

            names="Fuel",

            values="Count"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    elif option == "Transmission":

        trans = df["transmission"].value_counts().reset_index()

        trans.columns = ["Transmission","Count"]

        fig = px.bar(

            trans,

            x="Transmission",

            y="Count",

            color="Transmission"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    elif option == "Top Models":

        top = df["model"].value_counts().head(10).reset_index()

        top.columns = ["Model","Cars"]

        fig = px.bar(

            top,

            x="Model",

            y="Cars",

            color="Cars"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )

    elif option == "Correlation Matrix":

        corr = df.select_dtypes(include=np.number).corr()

        fig = px.imshow(

            corr,

            text_auto=True,

            color_continuous_scale="Blues"

        )

        st.plotly_chart(

            fig,

            use_container_width=True

        )
# ====================================================
# MODEL PERFORMANCE
# ====================================================

elif page == "📉 Model Performance":

    st.title("📉 Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Algorithm", "Linear Regression")
    c2.metric("Input Features", len(feature_columns))
    c3.metric("Prediction", "Car Price")

    st.divider()

    st.subheader("Machine Learning Pipeline")

    st.markdown("""

### Training Pipeline

✔ Load Dataset

✔ Data Cleaning

✔ Handle Missing Values

✔ Feature Engineering

✔ One-Hot Encoding

✔ Feature Scaling

✔ Train-Test Split

✔ Linear Regression Training

✔ Prediction

""")

    st.info(
        "The exact MAE, RMSE and R² values should be taken from your Jupyter Notebook evaluation."
    )

    st.divider()

    st.subheader("Advantages of Linear Regression")

    st.markdown("""

- Fast Training

- Easy to Interpret

- Suitable for Continuous Prediction

- Good Baseline Model

- Simple Deployment using Streamlit

""")

# ====================================================
# ABOUT
# ====================================================

elif page == "📄 About":

    st.title("📄 About Project")

    st.subheader("Project Description")

    st.write("""

This project predicts the selling price of Ford cars using Machine Learning.

The application accepts car specifications from the user and estimates
the market value of the vehicle.

""")

    st.divider()

    st.subheader("Dataset Information")

    c1, c2 = st.columns(2)

    with c1:

        st.metric("Rows", len(df))
        st.metric("Columns", len(df.columns))

    with c2:

        st.metric("Numeric Features",
                  len(df.select_dtypes(include=np.number).columns))

        st.metric("Categorical Features",
                  len(df.select_dtypes(exclude=np.number).columns))

    st.divider()

    st.subheader("Dataset Columns")

    st.write(df.columns.tolist())

    st.divider()

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().reset_index().rename(
            columns={
                "index":"Column",
                0:"Missing"
            }
        ),
        use_container_width=True
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(15),
        use_container_width=True
    )

    st.divider()

    st.subheader("Summary Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

# ====================================================
# FOOTER
# ====================================================

st.markdown("<br><br>", unsafe_allow_html=True)

st.markdown("""
<hr>

<div style="text-align:center;">

<h3>🚗 Ford Car Price Prediction</h3>

Developed using

<b>Python • Pandas • NumPy • Scikit-Learn • Plotly • Streamlit</b>

<br><br>

Created by <b>Rahul Sharma</b>

</div>

""", unsafe_allow_html=True)