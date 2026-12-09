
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

    st.markdown("""
    ### Exploring Plant Disease Through Image Analysis

    This application investigates how image processing and
    machine learning can distinguish healthy cherry leaves
    from those infected with powdery mildew.

    The project builds upon an initial analysis of whole-image
    color measurements by incorporating leaf segmentation,
    texture analysis, and pale-region detection.

    The application allows users to explore the dataset,
    investigate image features, compare classification
    models, and classify uploaded cherry leaf images.
    """)

    # ----------------------------------
    # RESEARCH QUESTION
    # ----------------------------------

    st.subheader("1. Research Question")

    st.info("""
    To what extent does isolating leaf tissue and incorporating
    color, texture, and disease-associated image features
    improve cherry powdery mildew classification compared
    with models using whole-image color measurements?
    """)

    # ----------------------------------
    # INTENDED AUDIENCE
    # ----------------------------------

    st.subheader("2. Intended Audience")

    st.markdown("""
    This application is intended primarily for:

    - Plant science researchers and students interested
      in image-based disease classification.
    - Data science students exploring feature engineering,
      image processing, and machine learning.
    - Educators demonstrating how numerical image features
      can support plant health research.

    The application is an educational and exploratory tool,
    not a replacement for professional plant disease diagnosis.
    """)

    # ----------------------------------
    # DATASET OVERVIEW
    # ----------------------------------

    st.subheader("3. Dataset Overview")

    total_images = len(df)

    healthy_count = (
        df["label"] == "Healthy"
    ).sum()

    mildew_count = (
        df["label"] == "Powdery Mildew"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Images", total_images)
    col2.metric("Healthy", healthy_count)
    col3.metric("Powdery Mildew", mildew_count)

    # Display the dataset class distribution
    class_counts = (
        df["label"]
        .value_counts()
        .rename_axis("Condition")
        .reset_index(name="Images")
    )

    fig = px.pie(
        class_counts,
        names="Condition",
        values="Images",
        hole=0.4,
        title="Cherry Leaf Dataset Composition"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Images were obtained from the PlantVillage dataset. "
        "The analysis uses 1,906 labeled cherry leaf images."
    )

    # ----------------------------------
    # METHODOLOGY
    # ----------------------------------

    st.subheader("4. Analytical Workflow")

    st.markdown("""
    The final project follows a reproducible image-analysis
    and machine-learning workflow.
    """)

    workflow = pd.DataFrame({
        "Stage": [
            "1. Data Preparation",
            "2. Exploratory Analysis",
            "3. Leaf Segmentation",
            "4. Feature Extraction",
            "5. Model Comparison",
            "6. Final Evaluation"
        ],

        "Description": [
            "Inspect and partition the image dataset.",
            "Explore RGB, brightness, and class differences.",
            "Estimate leaf regions and remove background pixels.",
            "Calculate leaf color, GLCM texture, and pale coverage.",
            "Compare four SVM feature representations.",
            "Evaluate the selected model on held-out test images."
        ]
    })

    st.dataframe(
        workflow,
        hide_index=True,
        use_container_width=True
    )

    # ----------------------------------
    # FINAL MODEL SUMMARY
    # ----------------------------------

    st.subheader("5. Final Classification Model")

    st.markdown("""
    Four feature representations were compared using
    Support Vector Machine classifiers.

    The selected final model combines seven measurements:

    - Average leaf red, green, and blue
    - Leaf brightness
    - GLCM contrast
    - GLCM homogeneity
    - Pale-region coverage
    """)

    m1, m2, m3 = st.columns(3)

    m1.metric("Test Accuracy", "96.15%")
    m2.metric("Balanced Accuracy", "96.00%")
    m3.metric("Accuracy Improvement", "+22.03 pp")

    st.caption(
        "The improvement compares the selected leaf-feature "
        "SVM against a whole-image color SVM on the same "
        "286-image held-out test dataset."
    )

    # ----------------------------------
    # APPLICATION NAVIGATION
    # ----------------------------------

    st.subheader("6. Explore the Application")

    st.markdown("""
    **Dataset Exploration:** Examine the dataset,
    class distribution, and training/validation/test partitions.

    **Feature Analysis:** Explore whole-image color,
    segmented-leaf color, texture, and pale-region measurements.

    **Correlation Analysis:** Investigate relationships
    and redundancy among numerical image features.

    **Model Performance:** Compare validation results,
    final test accuracy, and classification errors.

    **Live Prediction:** Upload a cherry leaf image,
    visualize segmentation, and generate a disease prediction.

    **Conclusions:** Review the major findings,
    limitations, and directions for future research.
    """)

    st.info(
        "Use the sidebar to navigate between the "
        "interactive analysis pages."
    )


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

    st.title("Image Feature Analysis")

    st.markdown("""
    This page explores the numerical measurements extracted
    from healthy and powdery mildew-infected cherry leaves.

    The final project expands the original whole-image color
    analysis by incorporating leaf segmentation, GLCM texture,
    and pale-region measurements.

    Explore how these features differ between disease categories.
    """)

    # ----------------------------------
    # DATA SELECTION
    # ----------------------------------

    st.subheader("1. Select Data for Exploration")

    # Default to training observations to reflect the
    # exploratory analysis performed during model development.
    selected_split = st.selectbox(
        "Choose dataset partition",
        ["Train", "Validation", "Test", "All"],
        index=0
    )

    if selected_split == "All":
        feature_data = df.copy()
    else:
        feature_data = df[
            df["split"] == selected_split
        ].copy()

    st.caption(
        f"Displaying {len(feature_data)} observations. "
        "Training data are the default because the initial "
        "feature investigation used the training partition."
    )

    # ----------------------------------
    # FEATURE CATEGORIES
    # ----------------------------------

    st.subheader("2. Explore Feature Distributions")

    feature_groups = {
        "Whole-Image Color": {
            "Average Red": "avg_red",
            "Average Green": "avg_green",
            "Average Blue": "avg_blue",
            "Brightness": "brightness"
        },

        "Segmented-Leaf Color": {
            "Average Leaf Red": "leaf_avg_red",
            "Average Leaf Green": "leaf_avg_green",
            "Average Leaf Blue": "leaf_avg_blue",
            "Leaf Brightness": "leaf_brightness"
        },

        "Leaf Texture": {
            "GLCM Contrast": "leaf_contrast",
            "GLCM Homogeneity": "leaf_homogeneity"
        },

        "Pale-Region Analysis": {
            "Pale Leaf Fraction": "pale_fraction"
        }
    }

    # Select a meaningful category of image measurements
    selected_group = st.selectbox(
        "Choose feature category",
        list(feature_groups.keys())
    )

    # Select a measurement within the chosen category
    group_features = feature_groups[selected_group]

    selected_label = st.selectbox(
        "Choose image feature",
        list(group_features.keys())
    )

    selected_feature = group_features[selected_label]

    # ----------------------------------
    # FEATURE DISTRIBUTION
    # ----------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            feature_data,
            x=selected_feature,
            color="label",
            barmode="overlay",
            opacity=0.65,
            nbins=35,
            histnorm="probability density",
            title=f"{selected_label} Distribution",
            labels={
                selected_feature: selected_label,
                "label": "Condition"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig2 = px.box(
            feature_data,
            x="label",
            y=selected_feature,
            color="label",
            points="outliers",
            title=f"{selected_label} by Condition",
            labels={
                selected_feature: selected_label,
                "label": "Condition"
            }
        )

        fig2.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # ----------------------------------
    # NUMERICAL COMPARISON
    # ----------------------------------

    st.subheader("3. Numerical Feature Comparison")

    summary = (
        feature_data
        .groupby("label")[selected_feature]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    summary.columns = [
        "Condition",
        "Images",
        "Mean",
        "Median",
        "Standard Deviation"
    ]

    st.dataframe(
        summary.style.format({
            "Mean": "{:.4f}",
            "Median": "{:.4f}",
            "Standard Deviation": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    # Provide context for the selected feature group
    if selected_group == "Whole-Image Color":

        st.info("""
        These measurements include both the leaf and its
        surrounding background.

        The original midterm classifier relied on these
        whole-image color features.

        Differences in image backgrounds may influence
        the measured RGB and brightness values.
        """)

    elif selected_group == "Segmented-Leaf Color":

        st.info("""
        These measurements use only pixels estimated
        to belong to the leaf.

        Comparing these distributions with whole-image
        measurements helps illustrate how removing
        background pixels changes the numerical features.
        """)

    elif selected_group == "Leaf Texture":

        st.info("""
        GLCM texture features summarize relationships
        between neighboring grayscale pixels within
        the segmented leaf.

        Contrast measures differences between neighboring
        intensity levels, while homogeneity measures
        how strongly neighboring intensities resemble
        one another.

        Both features summarize texture rather than
        directly identifying powdery mildew structures.
        """)

    elif selected_group == "Pale-Region Analysis":

        st.info("""
        Pale-region coverage estimates the fraction
        of segmented-leaf pixels meeting predetermined
        saturation and brightness thresholds.

        This is an exploratory image feature, not a
        validated disease severity measurement.

        Bright veins, reflections, and other pale tissue
        may also satisfy these thresholds.
        """)

    # ----------------------------------
    # WHOLE-IMAGE VS LEAF COLOR
    # ----------------------------------

    st.subheader("4. Effect of Leaf Segmentation")

    st.markdown("""
    The original project measured color across entire
    images, including leaf backgrounds.

    The final project uses a segmentation mask to
    calculate color measurements from leaf pixels alone.
    """)

    color_options = {
        "Red": ("avg_red", "leaf_avg_red"),
        "Green": ("avg_green", "leaf_avg_green"),
        "Blue": ("avg_blue", "leaf_avg_blue"),
        "Brightness": ("brightness", "leaf_brightness")
    }

    selected_color = st.selectbox(
        "Choose a color measurement to compare",
        list(color_options.keys())
    )

    whole_col, leaf_col = color_options[selected_color]

    # Prepare a paired feature comparison table
    compare_data = feature_data[
        ["label", whole_col, leaf_col]
    ].copy()

    compare_data = compare_data.melt(
        id_vars="label",
        value_vars=[whole_col, leaf_col],
        var_name="Representation",
        value_name="Intensity"
    )

    compare_data["Representation"] = (
        compare_data["Representation"].replace({
            whole_col: "Whole Image",
            leaf_col: "Segmented Leaf"
        })
    )

    fig3 = px.box(
        compare_data,
        x="label",
        y="Intensity",
        color="Representation",
        title=f"Whole-Image vs Leaf-Only {selected_color}",
        labels={"label": "Condition"}
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.markdown("""
    **Interpretation:** Differences between the two
    representations indicate that background pixels
    influence whole-image measurements.

    However, the extent of improvement in classification
    must be established through model evaluation rather
    than inferred from these distributions alone.
    """)

    # ----------------------------------
    # RGB SCATTERPLOT
    # ----------------------------------

    st.subheader("5. Red vs Blue Feature Relationships")

    st.markdown("""
    This scatterplot addresses the original project
    feedback by comparing average red and blue
    measurements simultaneously.

    Each point represents one image, colored by
    its known condition.
    """)

    scatter_representation = st.radio(
        "Choose color representation",
        ["Whole Image", "Segmented Leaf"],
        horizontal=True
    )

    if scatter_representation == "Whole Image":
        x_feature = "avg_red"
        y_feature = "avg_blue"
    else:
        x_feature = "leaf_avg_red"
        y_feature = "leaf_avg_blue"

    fig4 = px.scatter(
        feature_data,
        x=x_feature,
        y=y_feature,
        color="label",
        opacity=0.6,
        title=f"Red vs Blue — {scatter_representation}",
        labels={
            x_feature: "Average Red",
            y_feature: "Average Blue",
            "label": "Condition"
        }
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    st.caption(
        "Overlapping points indicate that color measurements "
        "alone may not distinguish all healthy and infected "
        "images. The final SVM combines color with additional "
        "texture and pale-region features."
    )


# ==================================
# CORRELATION ANALYSIS
# ==================================

elif page == "Correlation Analysis":

    st.title("Feature Correlation Analysis")

    st.markdown("""
    This page examines relationships among the numerical
    features extracted from cherry leaf images.

    Correlation analysis helps identify measurements that
    contain overlapping information and measurements that
    capture different aspects of leaf appearance.
    """)

    # ----------------------------------
    # DATA SELECTION
    # ----------------------------------

    st.subheader("1. Select Data for Analysis")

    # Use training observations by default
    selected_split = st.selectbox(
        "Choose dataset partition",
        ["Train", "Validation", "Test", "All"],
        index=0,
        key="correlation_split"
    )

    if selected_split == "All":
        corr_data = df.copy()
    else:
        corr_data = df[
            df["split"] == selected_split
        ].copy()

    st.caption(
        f"Using {len(corr_data)} images. "
        "Training observations are selected by default."
    )

    # ----------------------------------
    # FEATURE REPRESENTATIONS
    # ----------------------------------

    st.subheader("2. Correlation Heatmap")

    whole_image_features = [
        "avg_red",
        "avg_green",
        "avg_blue",
        "brightness"
    ]

    leaf_features = [
        "leaf_avg_red",
        "leaf_avg_green",
        "leaf_avg_blue",
        "leaf_brightness",
        "leaf_contrast",
        "leaf_homogeneity",
        "pale_fraction"
    ]

    all_features = (
        whole_image_features
        + ["leaf_fraction"]
        + leaf_features
    )

    feature_groups = {
        "Whole-Image Color": whole_image_features,
        "Final Seven Features": leaf_features,
        "All Extracted Features": all_features
    }

    selected_group = st.selectbox(
        "Choose feature representation",
        list(feature_groups.keys()),
        index=1
    )

    selected_features = feature_groups[selected_group]

    # Calculate Pearson correlations for the selected features
    corr_matrix = corr_data[
        selected_features
    ].corr(method="pearson")

    # Create an interactive heatmap
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=f"{selected_group} — Pearson Correlations"
    )

    fig.update_layout(
        height=650 if len(selected_features) > 7 else 550,
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("""
    **How to interpret the heatmap:**

    - Values near **+1** indicate strong positive
      linear relationships.
    - Values near **−1** indicate strong negative
      linear relationships.
    - Values near **0** indicate weak linear
      relationships.

    Correlation describes association, not causation.
    A low correlation does not necessarily mean that
    a feature is unimportant for classification.
    """)

    # ----------------------------------
    # STRONGEST FEATURE RELATIONSHIPS
    # ----------------------------------

    st.subheader("3. Strongest Feature Relationships")

    # Keep only the upper triangle to avoid repeating
    # each correlation pair twice
    upper_triangle = np.triu(
        np.ones(corr_matrix.shape, dtype=bool),
        k=1
    )

    # Extract unique feature pairs and correlations
    correlations = (
        corr_matrix
        .where(upper_triangle)
        .stack()
        .reset_index()
    )

    correlations.columns = [
        "Feature 1",
        "Feature 2",
        "Correlation"
    ]

    correlations["Absolute Correlation"] = (
        correlations["Correlation"].abs()
    )

    correlations = correlations.sort_values(
        "Absolute Correlation",
        ascending=False
    )

    st.dataframe(
        correlations.head(10).style.format({
            "Correlation": "{:.3f}",
            "Absolute Correlation": "{:.3f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "These are the strongest absolute Pearson "
        "correlations among the selected features."
    )

    # ----------------------------------
    # INTERACTIVE SCATTERPLOT
    # ----------------------------------

    st.subheader("4. Explore Individual Feature Relationships")

    st.markdown("""
    Select two features to examine their relationship
    directly. Each point represents one cherry leaf image.

    Points are colored by the known image category.
    """)

    col1, col2 = st.columns(2)

    with col1:
        x_feature = st.selectbox(
            "X-axis feature",
            selected_features,
            index=0,
            key="corr_x"
        )

    with col2:
        y_feature = st.selectbox(
            "Y-axis feature",
            selected_features,
            index=min(1, len(selected_features) - 1),
            key="corr_y"
        )

    if x_feature == y_feature:
        st.info(
            "Choose two different features to explore "
            "their relationship."
        )

    else:
        fig2 = px.scatter(
            corr_data,
            x=x_feature,
            y=y_feature,
            color="label",
            opacity=0.6,
            title=f"{x_feature} vs {y_feature}",
            labels={"label": "Condition"}
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        # Report the pairwise Pearson correlation
        pair_corr = corr_data[
            [x_feature, y_feature]
        ].corr().iloc[0, 1]

        st.metric(
            "Pearson Correlation",
            f"{pair_corr:.3f}"
        )

    # ----------------------------------
    # INTERPRETATION
    # ----------------------------------

    st.subheader("5. Interpretation")

    st.markdown("""
    The original whole-image color analysis showed
    strong relationships among RGB measurements and
    brightness.

    After segmenting the leaves, color measurements
    remained correlated because they describe related
    properties of the same pixels.

    GLCM contrast and homogeneity were negatively
    correlated, reflecting their different descriptions
    of neighboring intensity patterns.

    Pale-region coverage also showed relationships
    with several color measurements.

    These results help explain why the final project
    investigated multiple feature representations.

    However, correlation analysis alone cannot determine
    which features produce the strongest classifier.
    That question was evaluated using the validation
    experiments presented on the Model Performance page.
    """)

    st.info("""
    Principal Component Analysis (PCA) could be explored
    in future work to investigate dimensionality reduction
    among correlated image measurements.

    The current final classifier retains all seven
    selected features and does not apply PCA.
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
    This project examined whether isolating cherry leaf
    tissue and incorporating additional image measurements
    could improve classification of healthy and powdery
    mildew-infected images.
    """)

    # ----------------------------------
    # RESEARCH FINDINGS
    # ----------------------------------

    st.subheader("1. Key Findings")

    st.markdown("""
    **Leaf segmentation improved classification.**

    Removing background pixels and calculating color
    measurements directly from leaf tissue improved
    validation performance compared with whole-image color.

    **Texture provided additional information.**

    Incorporating GLCM contrast and homogeneity substantially
    improved validation accuracy and class-specific recall.

    **Pale-region coverage provided a smaller improvement.**

    Adding the pale-region fraction improved validation
    performance beyond leaf color and texture alone,
    particularly for identifying infected images.

    **Combining features produced the strongest model.**

    The selected seven-feature SVM achieved the highest
    validation balanced accuracy among the four
    representations investigated.
    """)

    # ----------------------------------
    # FINAL TEST RESULTS
    # ----------------------------------

    st.subheader("2. Final Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Final Test Accuracy", "96.15%")
    col2.metric("Balanced Accuracy", "96.00%")
    col3.metric("Correct Classifications", "275 / 286")

    st.markdown("""
    The final model correctly classified 275 of the
    286 held-out test images.

    Of the 11 incorrect predictions:

    - Seven healthy images were classified as infected.
    - Four infected images were classified as healthy.

    Healthy-leaf recall was 94.53%, while powdery mildew
    recall was 97.47%.
    """)

    # ----------------------------------
    # IMPROVEMENT OVER ORIGINAL MODEL
    # ----------------------------------

    st.subheader("3. Improvement Over Whole-Image Color")

    comparison = pd.DataFrame({
        "Feature Representation": [
            "Whole-Image Color",
            "Selected Leaf Features"
        ],
        "Test Accuracy": [
            212 / 286,
            275 / 286
        ]
    })

    fig = px.bar(
        comparison,
        x="Feature Representation",
        y="Test Accuracy",
        color="Feature Representation",
        text_auto=".1%",
        range_y=[0, 1],
        title="Final Test Accuracy Comparison"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success("""
    The expanded leaf-feature model improved held-out
    test accuracy by 22.03 percentage points compared
    with the original whole-image color representation.
    """)

    st.markdown("""
    This improvement reflects the combined contribution
    of the expanded image-processing workflow.

    Because the selected model incorporates multiple
    changes, the full improvement cannot be attributed
    to any one feature alone.
    """)

    # ----------------------------------
    # LIMITATIONS
    # ----------------------------------

    st.subheader("4. Project Limitations")

    st.markdown("""
    **Dataset generalizability**

    All images originated from the PlantVillage dataset.
    Results on held-out images from this dataset may not
    represent performance on independent field photographs.

    **Leaf segmentation**

    The segmentation algorithm generally isolates
    leaf tissue but may retain shadows, exclude small
    leaf regions, or produce imperfect boundaries.

    **Pale-region measurement**

    Pale-region coverage is based on color thresholds.
    Pale veins, lighting effects, and natural variation
    may be detected alongside disease-associated tissue.

    This measurement is not a validated estimate of
    powdery mildew severity.

    **Classification errors**

    Some healthy and infected images have overlapping
    color and texture characteristics.

    The final model made 11 incorrect predictions,
    demonstrating that high accuracy does not eliminate
    uncertainty.
    """)

    # ----------------------------------
    # FUTURE DIRECTIONS
    # ----------------------------------

    st.subheader("5. Future Research")

    st.markdown("""
    Future investigations could include:

    - Evaluating the classifier on independently
      collected cherry leaf photographs.
    - Quantitatively evaluating leaf segmentation
      against manually annotated masks.
    - Investigating more detailed localization of
      disease-associated image regions.
    - Exploring PCA to examine redundancy and
      dimensionality reduction among extracted features.
    - Comparing the current feature-based SVM with
      other classification approaches using a separate
      experimental design.

    These directions extend beyond the present
    project's primary research question.
    """)

    # ----------------------------------
    # FINAL INTERPRETATION
    # ----------------------------------

    st.subheader("6. Overall Conclusion")

    st.markdown("""
    The results demonstrate that meaningful feature
    engineering can improve image-based plant disease
    classification.

    Moving beyond whole-image color measurements to
    segmented-leaf color, texture, and pale-region
    features increased classification accuracy and
    improved recognition of both disease categories.

    The project illustrates how image processing,
    exploratory analysis, and machine learning can
    be integrated into a reproducible data product
    for plant science research and education.
    """)

    st.info("""
    This application is intended for educational
    exploration and research demonstration.

    Predictions should not be treated as definitive
    plant disease diagnoses.
    """)
