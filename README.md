# CMSE 830 — Cherry Leaf Powdery Mildew Detection

**Jazlyn Salazar | Michigan State University**

This repository contains midterm and final-project work on image-based classification of healthy and powdery mildew-infected cherry leaves. The final project studies the effects of leaf segmentation, texture, and pale-region features on SVM classification and provides a public Streamlit data product.

**[Open the interactive Streamlit application](https://powderymildew.streamlit.app)**

## Final project

Explore [`final_project/`](final_project/) for the application code, model artifacts, derived feature data, notebook, installation instructions, and reproducibility guidance. See the **[final-project README](final_project/README.md)** for details.

**Final results:** 1,906 PlantVillage images; 96.15% held-out test accuracy for the selected seven-feature SVM versus 74.13% for the whole-image color reference.

## Previous midterm work

The `midterm_project/` folder contains the original whole-image color analysis and earlier app. The final results use a revised, consistent training/validation/test methodology and builds upon the original midterm project work. 

## Attribution and limitations

Images originate from [PlantVillage on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset). The application is intended for educational exploration, not validated plant disease diagnosis. AI assistance and supporting references are disclosed in the final-project README, notebook, and written report.
