
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from PIL import Image
import joblib

from image_features import (FEATURE_NAMES, extract_prediction_features)

# Locate project files relative to app.py
BASE_DIR = Path(__file__).resolve().parent

# Load prepared feature measurements
@st.cache_data
def load_features():
    return pd.read_csv(BASE_DIR / "cherry_final_features.csv")

# Load the final trained model and its feature order
@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "models" / "cherry_svm.joblib")

    feature_names = joblib.load(BASE_DIR / "models" / "feature_names.joblib")

    return model, feature_names

df = load_features()
model, model_features = load_model()

# Ensure the saved model expects the same feature order
if list(model_features) != FEATURE_NAMES:
    st.error("Model and image features do not match.")
    st.stop()


# Define the directory containing app.py
BASE_DIR = Path(__file__).resolve().parent

# Load the final feature dataset
@st.cache_data
def load_features():
    return pd.read_csv(
        BASE_DIR / "cherry_final_features.csv"
    )

# Load the final trained model and its feature names
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models" / "cherry_svm.joblib"
    )

    feature_names = joblib.load(
        BASE_DIR / "models" / "feature_names.joblib"
    )

    return model, feature_names

# Load the final files
df = load_features()
model, model_features = load_model()


# ----------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------

page = st.sidebar.radio("Navigation", ["Overview", "Dataset Exploration", "Feature Analysis", "Correlation Analysis",
        "Model Performance", "Live Prediction", "Conclusions"])

# ==================================
# OVERVIEW
# ==================================

if page == "Overview":

    st.title("Cherry Leaf Powdery Mildew Detection")

    st.write("""This project uses image analysis and machine learning to classify cherry leaves as healthy or 
    infected with powdery mildew.""")

    healthy_count = (df["label"] == "Healthy").sum()
    mildew_count = (df["label"] == "Powdery Mildew").sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Healthy Images", healthy_count)
    col2.metric("Diseased Images", mildew_count)
    col3.metric("Total Images", len(df))

    st.subheader("Dataset Composition")

    label_counts = df["label"].value_counts()

    fig = px.pie(values=label_counts.values, names=label_counts.index, title="Healthy vs Powdery Mildew")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Features Used")

    st.markdown("""
    - Average Red
    - Average Green
    - Average Blue
    - Brightness
    - Width
    - Height
    """)

# ==================================
# DATASET EXPLORATION
# ==================================

elif page == "Dataset Exploration":

    st.title("Dataset Exploration")

    filter_option = st.selectbox(
        "Filter by Class",
        ["All", "Healthy", "Powdery Mildew"]
    )

    if filter_option == "All":
        filtered_df = df
    else:
        filtered_df = df[df["label"] == filter_option]

    st.subheader("Dataset Preview")
    st.dataframe(filtered_df)

    st.subheader("Dataset Shape")
    st.write(filtered_df.shape)

    st.subheader("Summary Statistics")
    st.dataframe(filtered_df.describe())

# ==================================
# FEATURE ANALYSIS
# ==================================

elif page == "Feature Analysis":

    st.title("Feature Analysis")

    feature = st.selectbox(
        "Choose Feature",
        [
            "avg_red",
            "avg_green",
            "avg_blue",
            "brightness"
        ]
    )

    st.subheader("Distribution")

    fig = px.histogram(
        df,
        x=feature,
        color="label",
        barmode="overlay",
        title=f"Distribution of {feature}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Comparison by Class")

    fig2 = px.box(
        df,
        x="label",
        y=feature,
        color="label",
        title=f"{feature} by Class"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    ### Interpretation

    This visualization compares the selected feature between healthy
    leaves and leaves infected with powdery mildew.

    Features showing greater separation between the groups may
    provide stronger predictive power for machine learning models.
    """)

# ==================================
# CORRELATION ANALYSIS
# ==================================

elif page == "Correlation Analysis":

    st.title("Correlation Analysis")

    corr = df[
        [
            "avg_red",
            "avg_green",
            "avg_blue",
            "brightness"
        ]
    ].corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Viridis",
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### Interpretation

    This heatmap shows the strength of relationships between image features.

    Values near 1 indicate strong positive relationships.

    The results suggest that brightness is strongly related to the
    average RGB values, which is expected because brighter images
    tend to contain higher overall color intensities.
    """)

# ==================================
# MODEL PERFORMANCE
# ==================================

elif page == "Model Performance":

    st.title("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        "74.9%"
    )

    col2.metric(
        "Precision",
        "76.0%"
    )

    col3.metric(
        "Recall",
        "75.0%"
    )

    col4.metric(
        "F1 Score",
        "74.0%"
    )

    st.subheader("Model Comparison")

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "Support Vector Machine"
        ],
        "Accuracy": [
            71.5,
            72.5,
            74.9
        ]
    })

    st.dataframe(results)

    fig = px.bar(
        results,
        x="Model",
        y="Accuracy",
        color="Model",
        title="Model Accuracy Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Support Vector Machine achieved the highest accuracy (74.9%)."
    )

    st.subheader("Dataset Split")

    split_df = pd.DataFrame({
        "Dataset": [
            "Training",
            "Validation",
            "Testing"
        ],
        "Images": [
            1334,
            286,
            286
        ]
    })

    st.dataframe(split_df)

    st.subheader("Random Forest Confusion Matrix")

    st.image(
        "confusion_matrix.png",
        caption="Random Forest Confusion Matrix"
    )

    st.markdown("""
    ### Interpretation

    The Random Forest model correctly identified most
    powdery mildew infections.

    The model occasionally classified healthy leaves
    as infected, but it rarely missed infected leaves.

    This behavior is desirable in plant disease
    detection because it reduces the chance of
    overlooking a diseased plant.
    """)

# ==================================
# CONCLUSIONS
# ==================================

elif page == "Conclusions":

    st.title("Conclusions")

    st.markdown("""
    ## Summary

    This project demonstrates the application of machine learning techniques
    for detecting powdery mildew in cherry leaves.

    The analysis revealed that certain image features, particularly brightness
    and average RGB values, are strong indicators of leaf health.

    The trained Support Vector Machine (SVM) model achieved a test accuracy
    of 74.9%, indicating its effectiveness in classifying leaf conditions.

    ## Future Work

    - Collect more diverse datasets to improve model generalization.
    - Experiment with deep learning approaches for potentially better performance.
    - Implement real-time detection capabilities for practical applications.
    """)

# ==================================
# LIVE PREDICTION
# ==================================

elif page == "Live Prediction":

    st.title("Cherry Leaf Disease Prediction")

    st.markdown("""
    Upload a cherry leaf image to classify it as **Healthy**
    or **Powdery Mildew** using the final trained SVM.

    The application segments the leaf, extracts color and
    texture measurements, and identifies pale regions.
    """)

    # Allow users to upload common image formats
    uploaded_file = st.file_uploader(
        "Upload a cherry leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            # Keep the uploaded bytes so both displays and
            # feature extraction use the same image.
            image_bytes = uploaded_file.getvalue()

            original_image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.subheader("1. Uploaded Image")

            st.image(
                original_image,
                caption="Original uploaded image",
                width=350
            )

            # Extract exactly the seven features used for training.
            # The shared function also returns segmentation images.
            (
                feature_values,
                resized_image,
                leaf_mask,
                isolated_leaf,
                pale_mask
            ) = extract_prediction_features(
                BytesIO(image_bytes)
            )

            st.subheader("2. Leaf Segmentation")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(
                    resized_image,
                    caption="Resized image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    (leaf_mask * 255).astype(np.uint8),
                    caption="Estimated leaf mask",
                    clamp=True,
                    use_container_width=True
                )

            with col3:
                st.image(
                    isolated_leaf,
                    caption="Isolated leaf",
                    use_container_width=True
                )

            st.caption(
                "The mask estimates which pixels belong to "
                "the leaf. It is not a disease-location mask."
            )

            # Show pale pixels as a red overlay on the image.
            st.subheader("3. Pale-Region Analysis")

            pale_overlay = resized_image.copy()

            pale_overlay[pale_mask] = (
                0.5 * pale_overlay[pale_mask].astype(float)
                + 0.5 * np.array([255, 60, 60])
            ).astype(np.uint8)

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    resized_image,
                    caption="Original resized image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    pale_overlay,
                    caption="Pale pixels highlighted in red",
                    use_container_width=True
                )

            st.metric(
                "Estimated pale leaf area",
                f"{feature_values['pale_fraction']:.1%}"
            )

            st.caption(
                "Pale-region coverage is an image feature, "
                "not a validated measurement of disease severity. "
                "Veins and lighting may also produce pale pixels."
            )

            # Arrange the feature values in the exact order
            # expected by the saved model.
            model_input = pd.DataFrame(
                [feature_values],
                columns=model_features
            )

            # Predict using the saved StandardScaler + SVM pipeline.
            predicted_label = model.predict(model_input)[0]

            st.subheader("4. Classification Result")

            if predicted_label == "Powdery Mildew":
                st.warning("Predicted: Powdery Mildew")

            elif predicted_label == "Healthy":
                st.success("Predicted: Healthy")

            else:
                st.info(f"Predicted category: {predicted_label}")

            # Display the seven numerical measurements.
            st.subheader("5. Extracted Image Features")

            feature_labels = {
                "leaf_avg_red": "Average Leaf Red",
                "leaf_avg_green": "Average Leaf Green",
                "leaf_avg_blue": "Average Leaf Blue",
                "leaf_brightness": "Leaf Brightness",
                "leaf_contrast": "GLCM Contrast",
                "leaf_homogeneity": "GLCM Homogeneity",
                "pale_fraction": "Pale-Region Fraction"
            }

            feature_table = pd.DataFrame({
                "Feature": [
                    feature_labels[name]
                    for name in model_features
                ],
                "Value": [
                    feature_values[name]
                    for name in model_features
                ]
            })

            st.dataframe(
                feature_table.style.format({"Value": "{:.4f}"}),
                use_container_width=True,
                hide_index=True
            )

            with st.expander("How does the model make predictions?"):
                st.markdown("""
                The image is resized to 128 × 128 pixels.

                A segmentation algorithm estimates the leaf region
                by comparing its color to the image background.

                Seven measurements are then extracted:

                - Average leaf red, green, blue, and brightness
                - GLCM contrast and homogeneity
                - Fraction of leaf pixels classified as pale

                These measurements are standardized using the
                scaler fitted during model training and supplied
                to an RBF-kernel Support Vector Machine.

                The model predicts one of two categories:
                Healthy or Powdery Mildew.
                """)

            st.subheader("6. Model Information")

            m1, m2, m3 = st.columns(3)

            m1.metric("Test Accuracy", "96.15%")
            m2.metric("Balanced Accuracy", "96.00%")
            m3.metric("Test Images", "286")

            st.caption(
                "These are results from the held-out PlantVillage "
                "test dataset, not a confidence estimate for "
                "this individual uploaded image."
            )

            st.info(
                "This classifier was developed using PlantVillage "
                "cherry leaf images. Predictions on photographs "
                "with different backgrounds, lighting, or image "
                "conditions may be less reliable. Results should "
                "not be treated as a definitive disease diagnosis."
            )

        except (ValueError, OSError, KeyError) as error:
            st.error(
                "The image could not be processed correctly."
            )
            st.exception(error)


# ==================================
# CONCLUSIONS
# ==================================

elif page == "Conclusions":

    st.title("Project Conclusions")

    st.markdown("""
    ## Summary

    This project developed a machine learning system for
    classifying cherry leaves as either Healthy or infected
    with Powdery Mildew.

    Image features were extracted from each leaf image,
    including average red, green, blue, and brightness
    values. These features were analyzed through
    exploratory data analysis and used to train machine
    learning models.
    """)

    st.markdown("""
    ## Key Findings

    - The dataset contained 1,906 cherry leaf images.
    - Healthy leaves and infected leaves showed measurable
      differences in color and brightness features.
    - Correlation analysis revealed strong relationships
      between brightness and RGB values.
    - Multiple machine learning models were evaluated,
      including Logistic Regression, Random Forest, and
      Support Vector Machine.
    - The Support Vector Machine achieved the highest
      classification accuracy of 74.9%.
    """)

    st.markdown("""
    ## Model Performance

    The final Support Vector Machine model achieved:

    - Accuracy: 74.9%
    - Precision: 76.0%
    - Recall: 75.0%
    - F1 Score: 74.0%

    These results demonstrate that simple image-derived
    color features can effectively distinguish between
    healthy leaves and leaves infected with powdery mildew.
    """)

    st.markdown("""
    ## Future Improvements

    Future work could improve performance by:

    - Incorporating texture-based image features.
    - Increasing the size of the training dataset.
    - Testing additional machine learning algorithms.
    - Implementing deep learning approaches such as
      Convolutional Neural Networks (CNNs).
    - Deploying the application to a cloud environment
      for public use.
    """)

    st.success(
        "The project successfully demonstrates an end-to-end machine learning workflow, including data exploration, feature engineering, model evaluation, and deployment through an interactive Streamlit application."
    )
