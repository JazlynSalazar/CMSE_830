"""CMSE 830 final project — redesigned Streamlit interface.

Place this file at final_project/app.py alongside image_features.py,
cherry_final_features.csv, and models/ containing the saved joblib files.
The numerical model and feature extraction are unchanged.
"""

from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, UnidentifiedImageError
from image_features import FEATURE_NAMES, extract_prediction_features

st.set_page_config(
    page_title="Cherry Leaf Powdery Mildew Detection | CMSE 830",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
GREEN = "#568567"
MINT = "#E6F0E3"
INK = "#324B3C"
GOLD = "#D988AC"
COLORS = {"Healthy": "#6F9F79", "Powdery Mildew": "#E296B4"}
SOURCE_COLORS = {"Whole image": "#E296B4", "Leaf only": "#6F9F79"}
METRIC_COLORS = {"Accuracy": "#6F9F79", "Balanced accuracy": "#E296B4"}
# A custom pink/green diverging scale for correlations (negative / zero / positive).
CORRELATION_SCALE = [[0.0, "#6F9F79"], [0.5, "#FFFCFD"], [1.0, "#D889AB"]]

st.markdown(
    """
<style>
/* Soft botanical pink and sage, consistently readable on a light background. */
:root { --rose: #E296B4; --rose-dark: #AC5679; --green: #568567;
        --ink: #324B3C; --sage: #E6F0E3; --surface: #FFFCFD; }
.stApp, [data-testid="stAppViewContainer"] > .main {
    background: linear-gradient(180deg,#FFF9FB 0%,#FDF9F8 48%,#F5F9F3 100%);
    color: var(--ink);
}
.block-container {max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem;}
h1,h2,h3 {letter-spacing:-.018em; color:#365443;}
h1 {font-size:clamp(1.9rem,3vw,2.65rem)!important; line-height:1.2;}
h2 {font-size:1.4rem!important;}
h3 {font-size:1.08rem!important;}
p,li {line-height:1.6;}
[data-testid="stSidebar"] {background:#FCEBF1; border-right:1px solid #EBCFD9;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#526B59;}
[data-testid="stSidebar"] [role="radiogroup"] label {border-radius:10px;}
[data-testid="stSidebar"] h3 {font-size:1.19rem!important;line-height:1.35;letter-spacing:-.01em;}
[data-testid="stMetric"] {background:#FFFDFE; padding:1rem 1.1rem;
    border:1px solid #EFDDE5; border-radius:18px; min-height:106px;
    box-shadow:0 2px 11px rgba(143,88,112,.045);}
[data-testid="stMetricLabel"] {color:#6D786E;}
[data-testid="stMetricValue"] {color:#41634E; font-weight:730;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#EEDCE2;}
[data-testid="stFileUploader"] {background:#FFFCFD; border-radius:17px;}
[data-testid="stAlert"] {border-radius:14px;}
[data-testid="stTabs"] button[aria-selected="true"] {color:#A85075; border-color:#D988AC;}
button[kind="primary"], div.stButton > button[kind="primary"] {
    background:#568567!important; color:#FFF!important; border-radius:10px; border:none;}
.hero {background:linear-gradient(118deg,#F9DCE8 0%,#FFF0F4 54%,#E2EFE2 100%);
    border:1px solid #ECCEDB; color:#365443; border-radius:24px;
    padding:2.25rem 2.3rem 2rem; margin-bottom:1.5rem;
    box-shadow:0 5px 24px rgba(168,80,117,.055);}
.hero h1 {color:#365443!important; margin:.6rem 0 .8rem;}
.hero p {color:#4D6D58; max-width:790px; font-size:1.04rem;}
.eyebrow {font-size:.78rem; font-weight:750; text-transform:uppercase;
    letter-spacing:.13em; color:#A85075;}
.section-kicker {font-size:.81rem; font-weight:750; color:#B46B8E;
    letter-spacing:.1em; margin-bottom:.3rem;}
.info-panel {background:#FFFDFE; border:1px solid #EEDCE5;
    border-radius:17px; padding:1.2rem 1.4rem; margin:.6rem 0 1rem;}
.info-panel b {color:#A85075;}
.soft-panel {background:#F7EDF1; border:1px solid #EBD6E0;
    border-radius:17px; padding:1.1rem 1.3rem; margin:.7rem 0 1.2rem;}
.result-positive {background:#E7F1E5; border-left:5px solid #6F9F79;
    border-radius:16px; padding:1.3rem; margin:1rem 0;}
.result-warning {background:#FCE9F1; border-left:5px solid #D988AC;
    border-radius:16px; padding:1.3rem; margin:1rem 0;}
.mini-heading {font-size:.83rem; font-weight:750; color:#9C587A;}
.small-muted {font-size:.87rem; color:#607569;}
.flower-rule {text-align:center; letter-spacing:.6rem; color:#C77E9D;
    font-size:1.1rem; margin:.3rem 0 1.1rem;}
hr {border-color:#EBD7DF;}
</style>
""",
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner="Loading feature dataset…")
def load_features():
    path = BASE_DIR / "cherry_final_features.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing required dataset file: {path}")
    return pd.read_csv(path)

@st.cache_resource(show_spinner="Loading trained classifier…")
def load_model():
    model_path = BASE_DIR / "models" / "cherry_svm.joblib"
    names_path = BASE_DIR / "models" / "feature_names.joblib"
    return joblib.load(model_path), list(joblib.load(names_path))

try:
    df = load_features()
    model, model_features = load_model()
except (FileNotFoundError, OSError, ValueError) as error:
    st.error("A required application file could not be loaded. Check the final_project folder in GitHub.")
    st.code(str(error))
    st.stop()

# Optional companion probability model; original classification stays unchanged.
@st.cache_resource(show_spinner="Loading probability estimator…")
def load_calibrated_model():
    path = BASE_DIR / "models" / "cherry_svm_calibrated.joblib"
    if not path.is_file():
        return None
    return joblib.load(path)

try:
    calibrated_model = load_calibrated_model()
except (OSError, ValueError, ImportError) as error:
    st.warning("Calibrated probability estimator could not be loaded; categorical prediction remains available.")
    calibrated_model = None

if model_features != FEATURE_NAMES:
    st.error("The saved model's feature order does not match image_features.py.")
    st.stop()

ALL_FEATURES = [
    "avg_red", "avg_green", "avg_blue", "brightness",
    "leaf_avg_red", "leaf_avg_green", "leaf_avg_blue", "leaf_brightness",
    "leaf_fraction", "leaf_contrast", "leaf_homogeneity", "pale_fraction",
]
FEATURE_LABELS = {
    "avg_red": "Whole-image red", "avg_green": "Whole-image green",
    "avg_blue": "Whole-image blue", "brightness": "Whole-image brightness",
    "leaf_avg_red": "Leaf red", "leaf_avg_green": "Leaf green",
    "leaf_avg_blue": "Leaf blue", "leaf_brightness": "Leaf brightness",
    "leaf_fraction": "Leaf area fraction", "leaf_contrast": "GLCM contrast",
    "leaf_homogeneity": "GLCM homogeneity", "pale_fraction": "Pale-region fraction",
}
FEATURE_GROUPS = {
    "Whole-image color": ["avg_red", "avg_green", "avg_blue", "brightness"],
    "Leaf-only color": ["leaf_avg_red", "leaf_avg_green", "leaf_avg_blue", "leaf_brightness"],
    "Leaf texture": ["leaf_contrast", "leaf_homogeneity"],
    "Pale coverage": ["pale_fraction"],
}


def heading(kicker, title, description=""):
    st.markdown(f'<div class="section-kicker">❀ &nbsp;{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.write(description)


def chart(fig, key=None):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=12),
        margin=dict(l=20, r=20, t=55, b=35),
        colorway=["#6F9F79", "#E296B4", "#B58FBF", "#8CBAA0"],
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


def filtered_split(key, default="Train"):
    split = st.selectbox("Dataset partition", ["Train", "Validation", "Test", "All"],
                         index=["Train", "Validation", "Test", "All"].index(default), key=key)
    return (df if split == "All" else df.loc[df["split"] == split]).copy(), split


PAGES = ["Overview", "Dataset Exploration", "Feature Analysis", "Correlation Analysis",
         "Model Performance", "Live Prediction", "Conclusions"]
# Short descriptions help visitors understand the purpose of each page.
PAGE_DESCRIPTIONS = {
    "Overview": "Start here to learn about the research question, dataset, and approach.",
    "Dataset Exploration": "Explore the cherry leaf dataset, class balance, and data splits.",
    "Feature Analysis": "Compare color, texture, and pale-region measurements.",
    "Correlation Analysis": "Discover how different image features relate to one another.",
    "Model Performance": "See the model comparisons, test accuracy, and classification errors.",
    "Live Prediction": "Upload a cherry leaf image to view its features and predicted class.",
    "Conclusions": "Review the main findings, limitations, and future directions.",
}

with st.sidebar:
    st.markdown("### ❀ Cherry Leaf Powdery Mildew Detection")
    st.caption("🌿 CMSE 830")
    st.divider()
    st.markdown("**Explore the project**")
    page = st.radio("Explore", PAGES, label_visibility="collapsed")
    st.divider()
    st.markdown("**˚˖𓍢ִ໋❀ On this page**")
    st.write(PAGE_DESCRIPTIONS[page])


if page == "Overview":
    st.markdown("""<div class="hero"><div class="eyebrow">˚˖𓍢ִ໋❀ &nbsp; Plant science × machine learning</div>
    <h1>Cherry Leaf Powdery Mildew Detection</h1>
    <p>Explore how isolating leaf tissue, measuring texture, and examining pale regions can improve image-based cherry powdery mildew classification. 🌿</p>
    <div style="color:#B66E92;font-size:1.15rem;margin-top:.55rem;">✿ &nbsp; ❀ &nbsp; ✿</div>
    </div>""", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Images", f"{len(df):,}")
    m2.metric("Healthy", f"{(df.label == 'Healthy').sum():,}")
    m3.metric("Powdery mildew", f"{(df.label == 'Powdery Mildew').sum():,}")
    m4.metric("Final test accuracy", "96.15%", delta="+22.03 pp vs color")
    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("The research question")
        st.markdown("""<div class="info-panel">To what extent does isolating leaf tissue and incorporating
        <b>color, texture, and pale-region features</b> improve powdery mildew classification compared with
        whole-image color alone?</div>""", unsafe_allow_html=True)
        st.subheader("From pixels to prediction")
        st.markdown("""**01 · Prepare**  — inspect 1,906 labeled images and maintain a 70/15/15 split.  
**02 · Segment** — estimate the leaf to reduce background interference.  
**03 · Describe** — extract four leaf-color, two GLCM texture, and one pale-region feature.  
**04 · Compare** — evaluate four SVM representations on validation data.  
**05 · Test** — assess the selected model on a reserved 286-image test set.""")
    with right:
        counts = df.label.value_counts().rename_axis("Condition").reset_index(name="Images")
        fig = px.pie(counts, names="Condition", values="Images", hole=.62,
                     color="Condition", color_discrete_map=COLORS)
        fig.update_traces(textposition="outside", textinfo="label+percent")
        fig.update_layout(title="Dataset composition", showlegend=False)
        chart(fig)
        st.markdown("""<div class="soft-panel"><b>Who is this for?</b><p>Plant science students,
        researchers, and educators exploring image-processing methods. This is an educational
        classification demonstration, not a confirmed diagnosis.</p></div>""", unsafe_allow_html=True)
    st.subheader("❀ Where to explore next")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### 🌷 Explore features")
            st.write("Compare whole-image, leaf-only, texture, and pale measurements.")
    with c2:
        with st.container(border=True):
            st.markdown("#### ❀ Compare models")
            st.write("See what improved from the midterm baseline to the final SVM.")
    with c3:
        with st.container(border=True):
            st.markdown("#### 🌿 Try a prediction")
            st.write("Upload a leaf photo and inspect the image-processing pipeline.")
    st.caption("Dataset: PlantVillage (Cherry healthy and powdery mildew categories).")

elif page == "Dataset Exploration":
    heading("01 / Explore", "Dataset explorer",
            "Understand the observations and the fixed partitions used throughout the project.")
    m1, m2, m3 = st.columns(3)
    m1.metric("All images", f"{len(df):,}")
    m2.metric("Healthy", f"{(df.label == 'Healthy').sum():,}")
    m3.metric("Infected", f"{(df.label == 'Powdery Mildew').sum():,}")
    t1, t2 = st.tabs(["Composition & splits", "Browse feature records"])
    with t1:
        a, b = st.columns(2)
        with a:
            c = df.label.value_counts().rename_axis("Condition").reset_index(name="Images")
            chart(px.bar(c, x="Condition", y="Images", color="Condition", text="Images",
                         color_discrete_map=COLORS, title="Class balance"))
        with b:
            splits = df.groupby(["split", "label"]).size().reset_index(name="Images")
            chart(px.bar(splits, x="split", y="Images", color="label", barmode="group",
                         category_orders={"split": ["Train", "Validation", "Test"]},
                         color_discrete_map=COLORS, title="Split composition"))
        split_counts = df.split.value_counts().reindex(["Train", "Validation", "Test"], fill_value=0)
        split_table = pd.DataFrame({"Partition": split_counts.index,
                                    "Images": split_counts.values,
                                    "Percent": split_counts.values / len(df)})
        st.dataframe(split_table.style.format({"Percent": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
        st.info("The partitions are fixed and stratified. Model selection used validation data; the test set was reserved for final evaluation.")
    with t2:
        x, y = st.columns(2)
        with x:
            category = st.selectbox("Condition", ["All", "Healthy", "Powdery Mildew"])
        with y:
            split_choice = st.selectbox("Partition", ["All", "Train", "Validation", "Test"])
        subset = df.copy()
        if category != "All":
            subset = subset[subset.label == category]
        if split_choice != "All":
            subset = subset[subset["split"] == split_choice]
        st.caption(f"{len(subset):,} matching records")
        st.dataframe(subset, use_container_width=True, hide_index=True, height=360)
        with st.expander("Summary statistics"):
            st.dataframe(subset[ALL_FEATURES].describe().T.style.format("{:.3f}"),
                         use_container_width=True)
    st.caption("Source: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")

elif page == "Feature Analysis":
    heading("02 / Explore", "What do the features reveal?",
            "Compare numerical signals across healthy and infected images.")
    data, split_choice = filtered_split("feature_split")
    a, b = st.columns([1, 1])
    with a:
        family = st.selectbox("Feature family", list(FEATURE_GROUPS))
    with b:
        feature = st.selectbox("Measurement", FEATURE_GROUPS[family],
                               format_func=lambda s: FEATURE_LABELS[s])
    t1, t2 = st.tabs(["Feature distributions", "Feature engineering"])
    with t1:
        a, b = st.columns(2)
        with a:
            chart(px.histogram(data, x=feature, color="label", barmode="overlay", opacity=.66,
                               histnorm="probability density", nbins=35,
                               color_discrete_map=COLORS,
                               labels={"label": "Leaf condition", feature: FEATURE_LABELS[feature]},
                               title=f"Distribution · {FEATURE_LABELS[feature]}"))
        with b:
            chart(px.box(data, x="label", y=feature, color="label", points="outliers",
                         color_discrete_map=COLORS,
                         labels={"label": "Leaf condition", feature: FEATURE_LABELS[feature]},
                         title="Comparison by leaf condition"))
        stats = data.groupby("label")[feature].agg(["count", "mean", "median", "std"])
        st.dataframe(stats.style.format({"mean": "{:.4f}", "median": "{:.4f}", "std": "{:.4f}"}),
                     use_container_width=True)
        if feature == "pale_fraction":
            st.info("Pale-region fraction describes bright, low-saturation leaf pixels. It is not a validated disease-severity measurement.")
        elif family == "Leaf texture":
            st.info("GLCM contrast and homogeneity summarize neighboring grayscale relationships within the segmented leaf, not individual fungal structures.")
    with t2:
        st.subheader("How does segmentation change measured color?")
        st.write("Compare measurements from the full image with measurements from the estimated leaf region. "
                 "The paired boxes represent the **same images** processed in two different ways.")
        color = st.selectbox("Color channel", ["Red", "Green", "Blue", "Brightness"], key="engineering_color")
        mapping = {"Red": ("avg_red", "leaf_avg_red"), "Green": ("avg_green", "leaf_avg_green"),
                   "Blue": ("avg_blue", "leaf_avg_blue"), "Brightness": ("brightness", "leaf_brightness")}
        wide = data[["label", *mapping[color]]].melt(id_vars="label", var_name="Representation", value_name="Intensity")
        wide["Representation"] = wide.Representation.replace({mapping[color][0]: "Whole image",
                                                                 mapping[color][1]: "Leaf only"})
        chart(px.box(wide, x="label", y="Intensity", color="Representation",
                     color_discrete_map=SOURCE_COLORS,
                     labels={"Representation": "Measurement region", "label": "Leaf condition"},
                     category_orders={"Representation": ["Whole image", "Leaf only"]},
                     title=f"{color}: whole image vs segmented leaf"))
        st.caption("Pink = whole image; green = leaf only. Color changes after segmentation do not, by themselves, prove improved classification.")

        st.divider()
        st.subheader("What information do texture and pale regions add?")
        st.write("The final model also uses two **masked GLCM texture features** and a **pale-region fraction**. "
                 "These were computed for segmented leaves only; they are not before/after texture comparisons.")
        extra_features = ["leaf_contrast", "leaf_homogeneity", "pale_fraction"]
        cols = st.columns(3)
        for col, measure in zip(cols, extra_features):
            with col:
                fig = px.box(data, x="label", y=measure, color="label",
                             color_discrete_map=COLORS, points=False,
                             labels={"label": "Condition", measure: FEATURE_LABELS[measure]},
                             title=FEATURE_LABELS[measure])
                fig.update_layout(showlegend=False, height=350)
                chart(fig)
        st.caption("Healthy = green; Powdery Mildew = pink. Overlap is expected: individual features are not definitive diagnostic tests.")
        st.markdown("**Why combine them?** Leaf-only color reduces background interference, "
                    "GLCM features summarize variation in neighboring pixel intensities, "
                    "and pale-region coverage captures a separate color-threshold signal. "
                    "The actual benefit of combining them is measured on the **Model Performance** page.")

elif page == "Correlation Analysis":
    heading("03 / Explore", "Relationships between features",
            "Examine redundancy and complementary signals in the extracted measurements.")
    data, _ = filtered_split("correlation_split")
    st.caption("Explore any two features with the interactive scatterplot below; feature distributions and engineering are on the Feature Analysis page.")
    groups = {
        "Final seven features": FEATURE_NAMES,
        "Whole-image color": FEATURE_GROUPS["Whole-image color"],
        "All measured features": ALL_FEATURES,
    }
    group = st.selectbox("Feature representation", list(groups))
    features = groups[group]
    corr = data[features].corr()
    fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale=CORRELATION_SCALE,
                    text_auto=".2f", aspect="auto", title="Pearson correlations",
                    labels={"color": "Pearson r"})
    fig.update_layout(height=600 if len(features) > 7 else 520, xaxis_tickangle=-45)
    chart(fig)
    st.caption("Green indicates negative correlations, pink indicates positive correlations, "
               "and near-white indicates relationships close to zero.")
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
    pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
    pairs["Absolute correlation"] = pairs.Correlation.abs()
    pairs = pairs.sort_values("Absolute correlation", ascending=False)
    with st.expander("Strongest correlated pairs", expanded=False):
        st.dataframe(pairs.head(10).style.format({"Correlation": "{:.3f}", "Absolute correlation": "{:.3f}"}),
                     hide_index=True, use_container_width=True)
    a, b = st.columns(2)
    with a:
        xfeat = st.selectbox("X feature", features, index=0, format_func=lambda f: FEATURE_LABELS[f])
    with b:
        yfeat = st.selectbox("Y feature", features, index=min(1, len(features)-1), format_func=lambda f: FEATURE_LABELS[f])
    if xfeat != yfeat:
        chart(px.scatter(data, x=xfeat, y=yfeat, color="label", opacity=.55,
                         color_discrete_map=COLORS, title="Explore a feature pair"))
        st.caption(f"Pearson correlation: **{data[[xfeat, yfeat]].corr().iloc[0,1]:.3f}**")
    else:
        st.info("Choose different features for X and Y.")
    st.info("PCA was suggested as a possible exploratory extension, but the final classifier uses the original seven engineered features without PCA.")

elif page == "Model Performance":
    heading("04 / Evaluate", "How well does it classify?",
            "Transparent model selection, held-out test results, and classification errors.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test accuracy", "96.15%")
    m2.metric("Balanced accuracy", "96.00%")
    m3.metric("Healthy recall", "94.53%")
    m4.metric("Mildew recall", "97.47%")
    t1, t2, t3 = st.tabs(["Validation selection", "Final test comparison", "Where the model fails"])
    with t1:
        validation = pd.DataFrame({
            "Model": ["A · Whole image", "B · Leaf color", "C · Leaf + texture", "D · All leaf features"],
            "Accuracy": [210/286, 245/286, 272/286, 277/286],
            "Balanced accuracy": [((67/128)+(143/158))/2, ((119/128)+(126/158))/2,
                                  ((125/128)+(147/158))/2, ((125/128)+(152/158))/2],
        })
        plot_df = validation.melt("Model", var_name="Metric", value_name="Score")
        chart(px.bar(plot_df, x="Model", y="Score", color="Metric", barmode="group",
                     color_discrete_map=METRIC_COLORS,
                     labels={"Metric": "Evaluation metric", "Score": "Validation score"},
                     range_y=[0, 1], title="Feature representation comparison"))
        st.dataframe(validation.style.format({"Accuracy": "{:.2%}", "Balanced accuracy": "{:.2%}"}),
                     hide_index=True, use_container_width=True)
        st.caption("All four SVM configurations used the same 1,334 training and 286 validation images. Model D was selected using validation balanced accuracy.")
    with t2:
        comparison = pd.DataFrame({"Model": ["Whole-image color", "Final leaf features"],
                                   "Accuracy": [212/286, 275/286],
                                   "Balanced accuracy": [((67/128)+(145/158))/2, ((121/128)+(154/158))/2]})
        chart(px.bar(comparison, x="Model", y="Accuracy", color="Model", text_auto=".1%",
                     range_y=[0, 1], title="Held-out test accuracy",
                     color_discrete_sequence=["#E296B4", "#6F9F79"]))
        st.dataframe(comparison.style.format({"Accuracy": "{:.2%}", "Balanced accuracy": "{:.2%}"}),
                     hide_index=True, use_container_width=True)
        st.success("The final leaf-feature workflow improved accuracy by 22.03 percentage points on the same held-out test images.")
        matrices = {"Whole-image color": np.array([[67, 61], [13, 145]]),
                    "Final leaf-feature model": np.array([[121, 7], [4, 154]])}
        selected = st.radio("Confusion matrix", list(matrices), index=1, horizontal=True)
        fig = px.imshow(matrices[selected], text_auto=True, x=["Healthy", "Powdery Mildew"],
                        y=["Healthy", "Powdery Mildew"], color_continuous_scale=[[0,"#FFF5F9"],[0.5,"#E8B8CD"],[1,"#A75D80"]],
                        labels={"x": "Predicted condition", "y": "Actual condition", "color": "Images"},
                        title=selected)
        chart(fig)
    with t3:
        x1, x2, x3 = st.columns(3)
        x1.metric("Correct", "275 / 286")
        x2.metric("Healthy → infected", "7")
        x3.metric("Infected → healthy", "4")
        st.markdown("""Some infected leaves appeared mostly green or subtly mottled, while some healthy
        leaves showed variation in coloration and texture. Visual inspection cannot establish the
        exact reason for a model prediction.""")
        st.info("Performance reflects held-out PlantVillage images, not independent field photography. Errors in segmentation or differences in lighting can affect generalization.")

elif page == "Live Prediction":
    heading("05 / Try it", "Analyze a leaf image",
            "Upload an image to inspect preprocessing, measured features, and the SVM classification.")
    st.markdown("""<div class="soft-panel"><b>What to expect</b><p>The model processes uploaded images at
    128 × 128 pixels. For the clearest demonstration, use a cherry leaf image with a simple background,
    similar to those used during model training.</p></div>""", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a leaf image", type=["png", "jpg", "jpeg"],
                                     help="PNG and JPEG images are supported.")
    if uploaded_file is None:
        st.markdown("""<div class="info-panel"><b>Ready when you are.</b><p>Upload a photograph above to
        view the original image, estimated leaf mask, isolated leaf, pale-region overlay, and the final prediction.</p></div>""", unsafe_allow_html=True)
    else:
        try:
            content = uploaded_file.getvalue()
            if len(content) > 15 * 1024 * 1024:
                raise ValueError("Please upload an image under 15 MB.")
            original = Image.open(BytesIO(content)).convert("RGB")
            features, resized, mask, isolated, pale_mask = extract_prediction_features(BytesIO(content))
            input_df = pd.DataFrame([features], columns=model_features)
            prediction = str(model.predict(input_df)[0])
            if prediction not in {"Healthy", "Powdery Mildew"}:
                raise ValueError(f"Unexpected model category: {prediction}")
            st.subheader("❀ Your leaf prediction")
            style = "result-positive" if prediction == "Healthy" else "result-warning"
            st.markdown(f'<div class="{style}"><div class="mini-heading">MODEL CLASSIFICATION</div>'
                        f'<h2 style="margin:0.2rem 0 !important;">{prediction}</h2>'
                        '<span class="small-muted">Based on the seven engineered features below.</span></div>',
                        unsafe_allow_html=True)
            # Preserve the originally validated SVM prediction; display separate
            # cross-validated calibrated probabilities only when exported.
            pale_col, probability_col = st.columns(2)
            with pale_col:
                st.metric("❀ Estimated pale leaf area", f"{features['pale_fraction']:.1%}")
                st.caption("Fraction of segmented leaf pixels passing the pale-color thresholds. Not measured disease severity.")
            with probability_col:
                if calibrated_model is not None:
                    classes = list(calibrated_model.classes_)
                    if set(classes) != {"Healthy", "Powdery Mildew"}:
                        st.error("Calibrated model has unexpected class labels.")
                    else:
                        probs = calibrated_model.predict_proba(input_df)[0]
                        p_mildew = float(probs[classes.index("Powdery Mildew")])
                        p_predicted = float(probs[classes.index(prediction)])
                        st.metric("Estimated probability of powdery mildew", f"{p_mildew:.1%}")
                        st.progress(float(np.clip(p_mildew, 0.0, 1.0)))
                        st.caption(f"Estimated probability of the displayed class ({prediction}): {p_predicted:.1%}. "
                                   "Calibrated using cross-validation on development data, not guaranteed confidence.")
                        calibrated_label = str(calibrated_model.predict(input_df)[0])
                        if calibrated_label != prediction:
                            st.warning("The probability estimator and the original classifier disagree on this image. "
                                       "Treat this prediction with additional caution.")
                else:
                    st.metric("Estimated disease probability", "Not calibrated yet")
                    st.caption("Upload models/cherry_svm_calibrated.joblib to show an estimated probability. "
                               "The existing SVM does not output calibrated probabilities.")
            st.caption("The classification above comes from the original final SVM (96.15% held-out test accuracy). "
                       "The companion probability estimator is a separate, calibrated model.")
            t1, t2, t3 = st.tabs(["Image processing", "Measured features", "Method & limitations"])
            with t1:
                cols = st.columns(3)
                with cols[0]:
                    st.image(original, caption="Uploaded image", use_container_width=True)
                with cols[1]:
                    st.image((mask * 255).astype(np.uint8), caption="Estimated leaf mask", use_container_width=True)
                with cols[2]:
                    st.image(isolated, caption="Estimated isolated leaf", use_container_width=True)
                st.caption("The mask estimates foreground leaf tissue; it does not locate disease.")
                overlay = resized.copy()
                overlay[pale_mask] = (.5 * resized[pale_mask].astype(float) + .5 * np.array([231, 114, 167])).astype(np.uint8)
                l, r = st.columns([1.25, 1])
                with l:
                    st.image(overlay, caption="Pale pixels highlighted in pink", use_container_width=True)
                with r:
                    st.metric("Estimated pale fraction", f"{features['pale_fraction']:.1%}")
                    st.markdown("Pale pixels satisfy fixed saturation and brightness thresholds. Veins and reflected light may also be highlighted.")
            with t2:
                feature_table = pd.DataFrame({"Measurement": [FEATURE_LABELS[f] for f in model_features],
                                              "Value": [features[f] for f in model_features]})
                st.dataframe(feature_table.style.format({"Value": "{:.4f}"}),
                             hide_index=True, use_container_width=True)
                st.caption("Features are passed in the saved model's original training order.")
            with t3:
                st.markdown("""1. Resize to **128 × 128 RGB**.  
2. Estimate leaf foreground using CIELAB color differences and Otsu thresholding.  
3. Extract leaf color, masked GLCM contrast/homogeneity, and pale fraction.  
4. Use the trained **StandardScaler + RBF SVM** pipeline to classify the image.""")
                st.info("Validated on held-out images from PlantVillage (96.15% test accuracy); accuracy may be lower on photographs from different conditions. This tool does not provide a definitive plant-disease diagnosis.")
        except (ValueError, OSError, UnidentifiedImageError, KeyError) as error:
            st.error("The uploaded image could not be processed. Try a standard RGB PNG or JPEG leaf photograph.")
            with st.expander("Error details"):
                st.code(str(error))

elif page == "Conclusions":
    heading("06 / Findings", "What did we learn?",
            "The final model improved test-set classification while leaving important generalizability questions open.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Selected model accuracy", "96.15%")
    m2.metric("Original color accuracy", "74.13%")
    m3.metric("Improvement", "+22.03 pp")
    st.write("")
    st.subheader("Three findings")
    with st.container(border=True):
        st.markdown("**01 · Isolating the leaf mattered.** Leaf-only color measurements improved validation performance over color measured across the entire image.")
        st.markdown("**02 · Texture contributed additional information.** GLCM contrast and homogeneity markedly improved classification beyond leaf color alone.")
        st.markdown("**03 · Pale coverage added a smaller gain.** The full seven-feature representation achieved the highest validation balanced accuracy.")
    st.subheader("What the errors remind us")
    st.markdown("""The selected model correctly classified **275 of 286** held-out test images. It mislabeled seven
    healthy images as infected and four infected images as healthy. Similar color and texture patterns can
    occur in both categories; image-processing masks can also be imperfect.""")
    st.subheader("Limitations & next steps")
    a, b = st.columns(2)
    with a:
        st.markdown("""<div class="info-panel"><b>Interpret cautiously</b><p>All observations came from the
        same PlantVillage source. The app's masks are estimates; pale fraction is not a validated severity
        score. Performance on different backgrounds, cameras, or lighting conditions is unknown.</p></div>""",
                    unsafe_allow_html=True)
    with b:
        st.markdown("""<div class="info-panel"><b>Where to go next</b><p>Test independent field
        images; evaluate segmentation against hand-labeled masks; investigate localized symptom
        representations and PCA as a separate exploratory extension.</p></div>""", unsafe_allow_html=True)
    st.caption("˚˖𓍢ִ໋❀  CMSE 830 final project · PlantVillage image analysis · Educational use only")
