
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

    st.markdown("""
    This page explores the cherry leaf image dataset used
    to develop and evaluate the classification models.

    The dataset contains images labeled as **Healthy**
    or **Powdery Mildew**.

    Each image was processed to extract whole-image color,
    segmented-leaf color, texture, and pale-region features.
    """)

    # ----------------------------------
    # DATASET OVERVIEW
    # ----------------------------------

    st.subheader("1. Dataset Overview")

    total_images = len(df)

    healthy_count = (df["label"] == "Healthy").sum()
    mildew_count = (
        df["label"] == "Powdery Mildew"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Images", total_images)
    col2.metric("Healthy Images", healthy_count)
    col3.metric("Powdery Mildew Images", mildew_count)

    # Plot the class distribution
    class_counts = (
        df["label"]
        .value_counts()
        .rename_axis("Condition")
        .reset_index(name="Images")
    )

    fig = px.bar(
        class_counts,
        x="Condition",
        y="Images",
        color="Condition",
        text="Images",
        title="Distribution of Cherry Leaf Conditions"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_title="Number of Images"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("""
    The dataset contains more powdery mildew images
    than healthy images.

    Because of this class imbalance, model evaluation
    includes balanced accuracy and class-specific recall,
    rather than relying only on overall accuracy.
    """)

    # ----------------------------------
    # DATASET SPLITS
    # ----------------------------------

    st.subheader("2. Training, Validation, and Testing")

    # Count images assigned to each dataset partition
    split_order = ["Train", "Validation", "Test"]

    split_counts = (
        df["split"]
        .value_counts()
        .reindex(split_order, fill_value=0)
    )

    split_table = pd.DataFrame({
        "Split": split_order,
        "Images": split_counts.values
    })

    split_table["Percentage"] = (
        split_table["Images"] / total_images * 100
    )

    st.dataframe(
        split_table.style.format({
            "Percentage": "{:.2f}%"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Compare disease categories within each partition
    split_class_counts = (
        df.groupby(["split", "label"])
        .size()
        .reset_index(name="Images")
    )

    fig2 = px.bar(
        split_class_counts,
        x="split",
        y="Images",
        color="label",
        barmode="group",
        category_orders={"split": split_order},
        title="Class Distribution Across Dataset Splits"
    )

    fig2.update_layout(
        xaxis_title="Dataset Split",
        yaxis_title="Number of Images",
        legend_title="Condition"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.caption(
        "The original stratified 70/15/15 split was used "
        "throughout model development. Training data were "
        "used for model fitting, validation data for model "
        "selection, and the held-out test set for final "
        "evaluation."
    )

    # ----------------------------------
    # INTERACTIVE DATA FILTERING
    # ----------------------------------

    st.subheader("3. Explore Individual Observations")

    # Filter by disease category
    selected_class = st.selectbox(
        "Select disease category",
        ["All", "Healthy", "Powdery Mildew"]
    )

    # Filter by dataset partition
    selected_split = st.selectbox(
        "Select dataset partition",
        ["All", "Train", "Validation", "Test"]
    )

    # Start with the complete exported feature table
    filtered_df = df.copy()

    if selected_class != "All":
        filtered_df = filtered_df[
            filtered_df["label"] == selected_class
        ]

    if selected_split != "All":
        filtered_df = filtered_df[
            filtered_df["split"] == selected_split
        ]

    st.write(
        f"Displaying {len(filtered_df)} observations."
    )

    # Display the filtered numerical measurements
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------
    # DESCRIPTIVE STATISTICS
    # ----------------------------------

    st.subheader("4. Descriptive Statistics")

    st.markdown("""
    The table below summarizes the selected observations.

    Values represent numerical measurements extracted
    from the images, rather than direct measurements
    of disease severity.
    """)

    numeric_features = [
        "avg_red",
        "avg_green",
        "avg_blue",
        "brightness",
        "leaf_avg_red",
        "leaf_avg_green",
        "leaf_avg_blue",
        "leaf_brightness",
        "leaf_fraction",
        "leaf_contrast",
        "leaf_homogeneity",
        "pale_fraction"
    ]

    # Avoid an error when a filter returns no observations
    if filtered_df.empty:
        st.warning(
            "No observations match the selected filters."
        )

    else:
        summary_table = (
            filtered_df[numeric_features]
            .describe()
            .T
        )

        st.dataframe(
            summary_table.style.format("{:.3f}"),
            use_container_width=True
        )

    # ----------------------------------
    # DATASET LIMITATIONS
    # ----------------------------------

    st.subheader("5. Dataset Considerations")

    st.info("""
    The dataset consists of PlantVillage cherry leaf images
    collected under relatively controlled conditions.

    The images may not represent the full variation
    encountered in natural field environments.

    Differences in lighting, backgrounds, leaf appearance,
    and symptom severity could affect model performance
    on independently collected images.
    """)

    st.markdown("""
    **Dataset source:**
    [PlantVillage Dataset on Kaggle](
    https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
    )
    """)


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

    st.markdown("""
    Four Support Vector Machine (SVM) classifiers were
    compared using different image feature representations.

    The goal was to determine whether isolating leaf tissue
    and incorporating texture and pale-region measurements
    improved classification compared with whole-image color.
    """)

    # ----------------------------------
    # FINAL TEST PERFORMANCE
    # ----------------------------------

    st.subheader("1. Final Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test Accuracy", "96.15%")
    col2.metric("Balanced Accuracy", "96.00%")
    col3.metric("Healthy Recall", "94.53%")
    col4.metric("Mildew Recall", "97.47%")

    st.caption(
        "These metrics were calculated using 286 held-out "
        "test images, including 128 healthy and 158 infected leaves."
    )

    # ----------------------------------
    # VALIDATION MODEL COMPARISON
    # ----------------------------------

    st.subheader("2. Validation Model Comparison")

    # Results from the 286-image validation dataset
    validation_results = pd.DataFrame({
        "Model": [
            "A: Whole-image color",
            "B: Leaf-only color",
            "C: Leaf color + texture",
            "D: All leaf features"
        ],
        "Accuracy": [
            210 / 286,
            245 / 286,
            272 / 286,
            277 / 286
        ],
        "Balanced Accuracy": [
            ((67 / 128) + (143 / 158)) / 2,
            ((119 / 128) + (126 / 158)) / 2,
            ((125 / 128) + (147 / 158)) / 2,
            ((125 / 128) + (152 / 158)) / 2
        ]
    })

    st.dataframe(
        validation_results.style.format({
            "Accuracy": "{:.2%}",
            "Balanced Accuracy": "{:.2%}"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Convert the table into a format suitable for plotting
    validation_plot = validation_results.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Balanced Accuracy"],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        validation_plot,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Validation Performance by Feature Representation",
        labels={"Score": "Validation Score"},
        range_y=[0, 1]
    )

    fig.update_layout(
        xaxis_tickangle=-20
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("""
    **Interpretation:** Leaf-only color measurements
    improved performance over whole-image color.

    Adding GLCM texture produced a larger additional gain,
    while pale-region coverage provided a smaller improvement.

    Model D achieved the highest validation balanced accuracy
    and was selected for final testing.
    """)

    # ----------------------------------
    # FINAL TEST COMPARISON
    # ----------------------------------

    st.subheader("3. Final Test Comparison")

    test_results = pd.DataFrame({
        "Model": [
            "Whole-image color",
            "Selected leaf-feature model"
        ],
        "Accuracy": [
            212 / 286,
            275 / 286
        ],
        "Balanced Accuracy": [
            ((67 / 128) + (145 / 158)) / 2,
            ((121 / 128) + (154 / 158)) / 2
        ]
    })

    st.dataframe(
        test_results.style.format({
            "Accuracy": "{:.2%}",
            "Balanced Accuracy": "{:.2%}"
        }),
        hide_index=True,
        use_container_width=True
    )

    fig2 = px.bar(
        test_results,
        x="Model",
        y="Accuracy",
        color="Model",
        title="Held-Out Test Accuracy",
        range_y=[0, 1],
        text_auto=".1%"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.metric(
        "Improvement in Test Accuracy",
        "+22.03 percentage points"
    )

    # ----------------------------------
    # TEST CONFUSION MATRICES
    # ----------------------------------

    st.subheader("4. Test Confusion Matrices")

    st.markdown("""
    Confusion matrices show how frequently each model
    correctly or incorrectly classified healthy and
    infected leaves.
    """)

    class_names = ["Healthy", "Powdery Mildew"]

    # Rows = actual conditions; columns = predictions
    color_matrix = np.array([
        [67, 61],
        [13, 145]
    ])

    final_matrix = np.array([
        [121, 7],
        [4, 154]
    ])

    matrix_options = {
        "Original Whole-Image Color": color_matrix,
        "Selected Leaf-Feature Model": final_matrix
    }

    selected_matrix_name = st.selectbox(
        "Choose a model to examine",
        list(matrix_options.keys()),
        index=1
    )

    selected_matrix = matrix_options[selected_matrix_name]

    fig3 = px.imshow(
        selected_matrix,
        x=class_names,
        y=class_names,
        color_continuous_scale="Blues",
        text_auto=True,
        labels={
            "x": "Predicted Condition",
            "y": "Actual Condition",
            "color": "Count"
        },
        title=selected_matrix_name
    )

    fig3.update_traces(
        hovertemplate=(
            "Actual: %{y}<br>"
            "Predicted: %{x}<br>"
            "Images: %{z}<extra></extra>"
        )
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # ----------------------------------
    # CLASSIFICATION ERRORS
    # ----------------------------------

    st.subheader("5. Final Classification Errors")

    error_col1, error_col2, error_col3 = st.columns(3)

    error_col1.metric("Correct Predictions", "275")
    error_col2.metric("Healthy Misclassified", "7")
    error_col3.metric("Infected Misclassified", "4")

    st.markdown("""
    The selected classifier incorrectly classified
    11 of the 286 held-out test images.

    Visual inspection suggested that some infected leaves
    had subtle pale or mottled regions, while some healthy
    leaves exhibited color and texture variation.

    These observations do not establish the causes of
    individual predictions.
    """)

    # ----------------------------------
    # LIMITATIONS
    # ----------------------------------

    st.subheader("6. Limitations")

    st.info("""
    These results were obtained using held-out images
    from the PlantVillage dataset.

    Performance may differ on images collected under
    different lighting conditions, backgrounds, or
    camera settings.

    The classifier is intended as an educational image
    analysis tool rather than a definitive plant disease
    diagnostic system.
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
