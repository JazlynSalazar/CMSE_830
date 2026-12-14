# Cherry Leaf Powdery Mildew Detection

**CMSE 830 Final Project | Michigan State University**  
**Author:** Jazlyn Salazar

**Live application:** https://powderymildew.streamlit.app  
**Repository:** https://github.com/JazlynSalazar/CMSE_830

## Project overview

This project investigates whether isolating cherry leaf tissue and extracting color, texture, and pale-region features improves classification of healthy and powdery mildew-infected leaf images compared with whole-image color alone. It extends an earlier midterm analysis into a reproducible machine-learning experiment and an interactive Streamlit application.

**Research question:** Can leaf segmentation, texture, and pale-region features improve cherry powdery mildew classification?

The application is intended for plant science students, researchers, and data science learners. It is an educational image-analysis tool, **not a validated plant disease diagnostic service**.

## Data

Images come from the [PlantVillage dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), downloaded in the notebook with `kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")`.

- **1,906** cherry leaf images; **854 Healthy**, **1,052 Powdery Mildew**.
- **Unit of observation:** One labeled leaf image.
- **Training:** 1,334 images (70%); **validation:** 286 (15%); **test:** 286 (15%).
- Stratified partitioning used random state **42** and was held fixed during model comparisons.
- Images were processed at **128 × 128 pixels**. SHA-256 checking found no exact duplicate files in this subset.

The Streamlit app uses a derived feature table (`cherry_final_features.csv`) rather than downloading all original images when it starts.

## Analytical workflow

1. **Original representation:** Mean whole-image red, green, blue, and weighted brightness.
2. **Leaf segmentation:** Estimate background from image corners in CIELAB space, threshold pixel-to-background color distance using Otsu's method, and clean the mask with morphological operations.
3. **Leaf-only color:** Extract mean RGB and weighted brightness inside the estimated leaf region.
4. **Masked texture:** Calculate GLCM contrast and homogeneity from adjacent grayscale pixel pairs within the leaf mask (32 intensity levels).
5. **Pale coverage:** Calculate the fraction of masked leaf pixels with HSV saturation ≤ 0.28 and value ≥ 0.55. This is **not** a validated disease-severity measurement.
6. **Classification:** Compare four feature representations using `StandardScaler` followed by an RBF-kernel SVM (`C=1`, `gamma='scale'`). Select using validation balanced accuracy; then refit on training and validation data and evaluate once on the held-out test set.

### Features compared

| Model | Input features | Validation accuracy |
| --- | --- | ---: |
| A | Whole-image RGB + brightness | 73.43% |
| B | Leaf-only RGB + brightness | 85.66% |
| C | Leaf-only color + GLCM contrast/homogeneity | 95.10% |
| D | Model C + pale-region fraction | **96.85%** |

## Final results

| Test metric | Whole-image color reference | Selected seven-feature SVM |
| --- | ---: | ---: |
| Accuracy | 74.13% | **96.15%** |
| Balanced accuracy | 72.06% | **96.00%** |
| Misclassified images (of 286) | 74 | **11** |

The final model classified **275 of 286** held-out test images correctly, with **94.53% recall for Healthy** and **97.47% recall for Powdery Mildew**. The improvement in test accuracy over the reference feature set was **22.03 percentage points**.

All test images came from PlantVillage; accuracy on independent field images has **not** been established. The image segmentation is not validated against manually labeled leaf masks.

## Streamlit application

**Launch online:** https://powderymildew.streamlit.app

The application has seven pages: Overview, Dataset Exploration, Feature Analysis, Correlation Analysis, Model Performance, Live Prediction, and Conclusions. Live Prediction lets a visitor upload a JPEG or PNG, view the original and segmented images, inspect extracted features and pale-region coverage, and obtain an SVM classification. If the separately fitted calibrated estimator is present, the app can also display an estimated probability. A calibrated probability is **not** a disease-severity percentage or a guarantee of correctness.

## Repository files

The final application expects the following files together. Confirm the actual paths in the GitHub repository before submission:

```text
CMSE_830/
├── README.md                         # Repository-level guide
├── midterm_project/                  # Midterm work
└── final_project/
    ├── README.md                     # This guide
    ├── app.py                        # Streamlit UI
    ├── image_features.py             # Shared image processing
    ├── cherry_final_features.csv     # Derived per-image features
    ├── requirements.txt              # App dependencies
    ├── models/
    │   ├── cherry_svm.joblib          # Final fitted StandardScaler + SVM
    │   ├── feature_names.joblib       # Model feature order
    │   └── cherry_svm_calibrated.joblib  # Optional probability estimator
    └── Salazar_CMSE830_Final.ipynb    # Final analytical notebook
```

The main report, slides, and narrated video may also be linked or stored in a `deliverables/` folder. 

## Run the Streamlit app locally

Python **3.11 or 3.12** is recommended for a fresh environment, but saved scikit-learn/joblib artifacts should be loaded with versions compatible with those used for model training. Check the actual version of scikit-learn in the training environment and pin it in `requirements.txt` if needed. Never load untrusted `.joblib` files.

From the repository root:

```bash
git clone https://github.com/JazlynSalazar/CMSE_830.git
cd CMSE_830/final_project
python -m venv .venv
source .venv/bin/activate  # macOS/Linux; Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app expects `cherry_final_features.csv`, `image_features.py`, and the two required `.joblib` files in the paths shown above. No API key is needed for a local app run if those files are already present.

### Reproduce the notebook analysis

The notebook has additional analysis dependencies, including `kagglehub` and Jupyter. Install these in an appropriate environment:

```bash
python -m pip install jupyterlab kagglehub
jupyter lab
```

Open `Salazar_CMSE830_Final.ipynb` and run the cells in order. The notebook downloads or locates the Kaggle PlantVillage dataset, prepares the original fixed split, calculates features, and performs the model comparisons and held-out test evaluation. Kaggle access/network connectivity and sufficient space for images are required. **Do not rerun model selection based on the held-out test results.**

After training, the notebook's export cells generate the model artifacts and derived CSV for deployment. Keep the feature names and order consistent between the notebook, `image_features.py`, and the saved model.

## Reproducibility checks

- Run `python -m py_compile app.py image_features.py` to check syntax.
- Run `streamlit run app.py` and open every page.
- Upload a known Healthy and Powdery Mildew image. Compare extracted values and predictions with the notebook using the **same image**.
- Check that the exported feature table contains **1,906** rows and the required `label` and `split` columns.
- Confirm that the original and reloaded model generate the same test predictions in the notebook.
- Confirm all links and deliverables are accessible to the instructor.

## Limitations

The images share a dataset source and may be visually or environmentally similar; an image-level holdout does not prove generalization to new plants, cameras, backgrounds, or field conditions. Segmentation can fail on complex backgrounds. Pale thresholds detect some veins, glare, and natural color differences. Probability estimates, when available, are model estimates, not disease measurements.

## AI assistance

OpenAI ChatGPT (GPT-6) assisted with code development and debugging, experimental organization, explanations of image-processing and SVM methods, and Streamlit layout. Suggestions were checked by running notebook/app code, inspecting segmentation outputs and feature values, and reviewing model metrics. The notebook and report provide the complete AI-use disclosure. 

## References

- PlantVillage dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. https://arxiv.org/abs/1511.08060
- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. https://doi.org/10.3389/fpls.2016.01419
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. https://doi.org/10.1109/TSMC.1973.4309314
- Otsu, N. (1979). A threshold selection method from gray-level histograms. https://doi.org/10.1109/TSMC.1979.4310076
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. https://jmlr.org/papers/v12/pedregosa11a.html
- van der Walt, S., et al. (2014). scikit-image: Image processing in Python. https://doi.org/10.7717/peerj.453
