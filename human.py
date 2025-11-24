import streamlit as st
import pandas as pd
import numpy as np
import zipfile

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

# -------------------------------------------------------
# Sidebar Navigation
# -------------------------------------------------------
st.sidebar.title("📌 Navigation")
menu = st.sidebar.radio(
    "Go to:",
    ["🏠 Home", "📂 Load Dataset","📊 EDA", "🤖 Classification", "🌀 Clustering"]
)

# Global variables (to keep dataset & models in memory)
if "df" not in st.session_state:
    st.session_state.df = None
if "clf" not in st.session_state:
    st.session_state.clf = None
if "kmeans" not in st.session_state:
    st.session_state.kmeans = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = None


if menu == "🏠 Home":
    st.title("🎤 Human Voice Classification & Clustering")
    st.write("""
    🔹 Project Objective

The main goal of this project is to:

Analyze voice features

Build models for classification

Apply clustering techniques

Evaluate model performance

Provide an interactive Streamlit application for prediction and visualization
    """)


# -------------------------------------------------------
# LOAD DATA PAGE
# -------------------------------------------------------
elif menu == "📂 Load Dataset":
    st.title("📂 Upload ZIP File Containing CSV")

    uploaded_file = st.file_uploader("c:/Users/91997/Downloads/human voice clustering.zip", type="zip")

    if uploaded_file:
        with zipfile.ZipFile(uploaded_file, 'r') as z:
            file_list = z.namelist()
            st.write("Files found:", file_list)

            selected_file = st.selectbox("Select CSV file", file_list)

            if selected_file.endswith(".csv"):
                with z.open(selected_file) as f:
                    df = pd.read_csv(f)
                    st.dataframe(df)
                    st.session_state.df = df  # Save dataframe

        if st.session_state.df is not None:
            df = st.session_state.df

            # -------------------------------
            # Use only first 10 features
            # -------------------------------
            st.session_state.feature_cols = df.columns[:10]
            X = df[st.session_state.feature_cols]

            if "label" not in df.columns:
                st.error("Dataset must contain a 'label' column!")
                st.stop()

            y = df["label"]

            # -------------------------------
            # Scaling
            # -------------------------------
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            st.session_state.scaler = scaler

            # -------------------------------
            # Classification Model
            # -------------------------------
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42
            )

            clf = RandomForestClassifier(random_state=42)
            clf.fit(X_train, y_train)
            st.session_state.clf = clf

            # -------------------------------
            # Clustering Model
            # -------------------------------
            kmeans = KMeans(n_clusters=2, random_state=42)
            kmeans.fit(X_scaled)
            st.session_state.kmeans = kmeans

            st.success("🎉 Models Trained Successfully!")



# =========================
# 📊 EDA PAGE
# =========================
elif menu == "📊 EDA":
    if st.session_state.df is None:
        st.warning("Please upload dataset first.")
        st.stop()

    st.title("📊 Exploratory Data Analysis")

    df = st.session_state.df  # Load dataset

        # =============================
        # Spectral Features Distribution
        # =============================
    st.subheader("🔹 Spectral Features Distribution")
    spectral_features = [
            "mean_spectral_centroid","std_spectral_centroid",
            "mean_spectral_bandwidth","std_spectral_bandwidth",
            "mean_spectral_contrast", "mean_spectral_flatness",
            "mean_spectral_rolloff"

        ]

    available = [c for c in spectral_features if c in df.columns]
    if available:
        fig = df[available].hist(figsize=(12, 8))
        st.pyplot(plt.gcf())

        # =============================
        # Pitch Features Distribution
        # =============================
        st.subheader("🔹 Pitch Features Distribution")
        pitch_features = ["mean_pitch","min_pitch","max_pitch","std_pitch"]
        available = [c for c in pitch_features if c in df.columns]

        if available:
            df[available].hist(figsize=(12, 8))
            st.pyplot(plt.gcf())

        # =============================
        # MFCC Means Features
        # =============================
        st.subheader("🔹 MFCC Mean Features")
        mfcc_means = [col for col in df.columns if "mfcc" in col and "mean" in col]
        if mfcc_means:
            df[mfcc_means].hist(figsize=(12, 8))
            st.pyplot(plt.gcf())

        # =============================
        # MFCC Standard Features
        # =============================
        st.subheader("🔹 MFCC Std Features")
        mfcc_stds = [col for col in df.columns if "mfcc" in col and "std" in col]
        if mfcc_stds:
            df[mfcc_stds].hist(figsize=(12, 8))
            st.pyplot(plt.gcf())

        # =============================
        # Pitch by Gender
        # =============================
        if "label" in df.columns:
            st.subheader("🔹 Pitch by Gender")
            if "mean_pitch" in df.columns:
                fig = plt.figure(figsize=(6, 4))
                sns.boxplot(x="label", y="mean_pitch", data=df)
                st.pyplot(fig)
   

        # ======================================
        # Mean Spectral Centroid by Gender
        # ======================================

        st.subheader("🔹 Mean Spectral Centroid by Gender")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x="label", y="mean_spectral_centroid", data=df, ax=ax)
        ax.set_title("Mean Spectral Centroid by Gender")

        st.pyplot(fig)


        # ======================================
        # std Spectral Centroid by Gender
        # ======================================
        
        st.subheader("🔹 Std Spectral Centroid by Gender")

        fig, ax = plt.subplots(figsize=(8,5))
        sns.boxplot(x="label", y="std_spectral_centroid", data=df, ax=ax)
        ax.set_title("Std Spectral Centroid by Gender")

        st.pyplot(fig)


        # =============================
        # Correlation Heatmap
        # =============================
        st.subheader("🔹 Correlation Heatmap")
        fig = plt.figure(figsize=(14, 10))
        sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
        st.pyplot(fig)



        # =============================
        # Feature Skewness
        # =============================
        st.subheader("🔹 Feature Skewness")
        st.write(df.skew().sort_values(ascending=False))




# -------------------------------------------------------
# CLASSIFICATION PAGE
# -------------------------------------------------------
elif menu == "🤖 Classification":
    st.title("🤖 Classification Prediction")

    if st.session_state.df is None:
        st.warning("Please upload dataset first.")
        st.stop()

    feature_cols = st.session_state.feature_cols

    # User inputs
    user_data = []
    for col in feature_cols:
        value = st.number_input(f"Enter value for {col}", value=0.0)
        user_data.append(value)

    user_array = np.array(user_data).reshape(1, -1)
    user_scaled = st.session_state.scaler.transform(user_array)

    if st.button("Predict Class Label"):
        pred = st.session_state.clf.predict(user_scaled)[0]
        st.success(f"Predicted Class: **{pred}**")


# -------------------------------------------------------
# CLUSTERING PAGE
# -------------------------------------------------------
elif menu == "🌀 Clustering":
    st.title("🌀 Clustering Prediction")

    if st.session_state.df is None:
        st.warning("Please upload dataset first.")
        st.stop()

    feature_cols = st.session_state.feature_cols

    # Input fields
    user_data = []
    for col in feature_cols:
        value = st.number_input(f"Enter value for {col}", value=0.0)
        user_data.append(value)

    user_array = np.array(user_data).reshape(1, -1)
    user_scaled = st.session_state.scaler.transform(user_array)

    if st.button("Predict Cluster"):
        cluster = st.session_state.kmeans.predict(user_scaled)[0]
        st.success(f"Assigned Cluster: **Cluster {cluster}**")

