"""Shared image feature extraction for CMSE 830 cherry-leaf classification.

Functions and thresholds match Salazar_CMSE830_Final.ipynb.
Do not change feature calculations without retraining and validating the SVM.
"""

import numpy as np
from PIL import Image
from skimage import color, filters, morphology
from scipy import ndimage as ndi

# Fixed preprocessing parameters used to train the saved classifier.
IMAGE_SIZE = (128, 128)
GLCM_LEVELS = 32
PALE_SATURATION_MAX = 0.28
PALE_VALUE_MIN = 0.55

# The trained SVM expects these features in this exact order.
FEATURE_NAMES = [
    "leaf_avg_red",
    "leaf_avg_green",
    "leaf_avg_blue",
    "leaf_brightness",
    "leaf_contrast",
    "leaf_homogeneity",
    "pale_fraction",
]


def segment_leaf(filepath):
    """
    Estimate the leaf region using color differences from the background.

    Returns
    -------
    image : ndarray
        Original RGB image resized to 128 x 128 pixels.
    mask : ndarray
        Boolean mask identifying the estimated leaf region.
    isolated : ndarray
        RGB image with background pixels replaced by white.
    """

    # Load the image and standardize its color format and dimensions
    with Image.open(filepath) as img:
        image = np.asarray(img.convert("RGB").resize(IMAGE_SIZE), dtype=np.uint8)

    # Convert RGB values to CIELAB for color-distance calculations
    lab_image = color.rgb2lab(image)

    # Collect small samples from all four corners of the image
    corner_size = 12

    corners = np.concatenate([lab_image[:corner_size, :corner_size].reshape(-1, 3),
        lab_image[:corner_size, -corner_size:].reshape(-1, 3),
        lab_image[-corner_size:, :corner_size].reshape(-1, 3),
        lab_image[-corner_size:, -corner_size:].reshape(-1, 3)])

    # Estimate the background color using the median corner color
    background_color = np.median(corners, axis=0)

    # Calculate each pixel's distance from the estimated background
    color_distance = np.linalg.norm(lab_image - background_color, axis=2)

    # Apply Otsu thresholding to identify candidate leaf pixels
    threshold = filters.threshold_otsu(color_distance)
    mask = color_distance > threshold

    # Connect small gaps in the foreground
    mask = morphology.binary_closing(mask, footprint=morphology.disk(3))

    # Identify connected foreground regions
    labeled_mask, number_regions = ndi.label(mask)

    if number_regions > 0:
        # Keep the largest connected region as the candidate leaf
        region_sizes = np.bincount(labeled_mask.ravel())
        region_sizes[0] = 0

        largest_region = region_sizes.argmax()
        mask = labeled_mask == largest_region

        # Fill holes enclosed within the leaf region
        mask = ndi.binary_fill_holes(mask)

    # Create a visualization with the background replaced by white
    isolated = image.copy()
    isolated[~mask] = 255

    return image, mask, isolated

def extract_leaf_color_features(filepath):
    """
    Extract RGB and brightness measurements from the estimated leaf region.

    Parameters
    ----------
    filepath : str
        Path to a cherry leaf image.

    Returns
    -------
    dict
        Leaf-specific color measurements and mask coverage.
    """

    # Segment the image to identify candidate leaf pixels
    image, mask, isolated = segment_leaf(filepath)

    # Check that the segmentation contains at least one leaf pixel
    if not mask.any():
        return {"leaf_avg_red": np.nan, "leaf_avg_green": np.nan, "leaf_avg_blue": np.nan,
            "leaf_brightness": np.nan, "leaf_fraction": 0.0}

    # Select only RGB values corresponding to estimated leaf pixels
    leaf_pixels = image[mask].astype(np.float32)

    # Calculate average red, green, and blue intensities
    avg_red = leaf_pixels[:, 0].mean()
    avg_green = leaf_pixels[:, 1].mean()
    avg_blue = leaf_pixels[:, 2].mean()

    # Calculate brightness from the selected RGB pixels
    brightness = (0.299 * leaf_pixels[:, 0] + 0.587 * leaf_pixels[:, 1] + 0.114 
        * leaf_pixels[:, 2]).mean()

    # Calculate the fraction of the image identified as leaf tissue
    leaf_fraction = mask.mean()

    return {"leaf_avg_red": float(avg_red), "leaf_avg_green": float(avg_green),
        "leaf_avg_blue": float(avg_blue), "leaf_brightness": float(brightness),
        "leaf_fraction": float(leaf_fraction)}

def extract_masked_glcm(image, mask):
    """
    Calculate GLCM contrast and homogeneity from estimated leaf pixels.

    Horizontal and vertical neighboring pixel pairs are included only
    when both pixels belong to the segmentation mask.
    """

    # Convert the RGB image to grayscale intensity values
    gray = np.asarray(Image.fromarray(image).convert("L"), dtype=np.uint8)

    # Quantize grayscale values from 256 levels to 32 levels
    quantized = gray // (256 // GLCM_LEVELS)

    # Create an empty GLCM for neighboring pixel pairs
    glcm = np.zeros((GLCM_LEVELS, GLCM_LEVELS), dtype=np.float64)

    # Evaluate horizontal and vertical neighboring pixels
    offsets = [(0, 1), (1, 0)]

    for dy, dx in offsets:

        # Select corresponding source and neighboring pixel arrays
        first = quantized[:quantized.shape[0]-dy,
                          :quantized.shape[1]-dx]

        second = quantized[dy:, dx:]

        # Include only pairs where both pixels belong to the leaf
        valid_pairs = (mask[:mask.shape[0]-dy, :mask.shape[1]-dx] & mask[dy:, dx:])

        # Count grayscale intensity pairs
        pair_counts = np.bincount((first[valid_pairs].astype(np.int32) * GLCM_LEVELS
                + second[valid_pairs].astype(np.int32)), minlength=GLCM_LEVELS ** 2)

        glcm += pair_counts.reshape(GLCM_LEVELS, GLCM_LEVELS)

    # Return missing values if there are no valid neighboring pairs
    if glcm.sum() == 0:
        return {"leaf_contrast": np.nan, "leaf_homogeneity": np.nan}

    # Make the matrix symmetric and normalize its total frequency
    glcm = glcm + glcm.T
    glcm = glcm / glcm.sum()

    # Construct grayscale level indices for the GLCM equations
    i, j = np.indices(glcm.shape)

    # Contrast increases as neighboring pixel intensities differ
    contrast = np.sum(glcm * (i - j) ** 2)

    # Homogeneity is higher for similar neighboring intensities
    homogeneity = np.sum(glcm / (1 + (i - j) ** 2))

    return {"leaf_contrast": float(contrast), "leaf_homogeneity": float(homogeneity)}

def extract_pale_features(image, mask):
    """
    Estimate the proportion of leaf pixels that are
    relatively bright and low in color saturation.
    """

    # Convert RGB pixel values to the 0–1 range
    image_float = image.astype(np.float32) / 255.0

    # Convert RGB to HSV color space
    hsv_image = color.rgb2hsv(image_float)

    saturation = hsv_image[:, :, 1]
    value = hsv_image[:, :, 2]

    # Identify candidate pale pixels inside the estimated leaf
    pale_mask = (mask & (saturation <= PALE_SATURATION_MAX) & (value >= PALE_VALUE_MIN))

    # Measure the proportion of the leaf classified as pale
    leaf_area = mask.sum()

    pale_fraction = (pale_mask.sum() / leaf_area
        if leaf_area > 0
        else np.nan)

    return {"pale_fraction": float(pale_fraction), "pale_mask": pale_mask}

def extract_prediction_features(image_source):
    """Return model-ready features and useful images for Streamlit display.

    image_source can be a file path or an uploaded file-like object.
    """
    image, mask, isolated = segment_leaf(image_source)

    if not mask.any():
        raise ValueError("No leaf pixels were detected in this image.")

    leaf_pixels = image[mask].astype(np.float32)
    # Use the identical weighted brightness calculation from the notebook.
    brightness = (
        0.299 * leaf_pixels[:, 0]
        + 0.587 * leaf_pixels[:, 1]
        + 0.114 * leaf_pixels[:, 2]
    ).mean()
    values = {
        "leaf_avg_red": float(leaf_pixels[:, 0].mean()),
        "leaf_avg_green": float(leaf_pixels[:, 1].mean()),
        "leaf_avg_blue": float(leaf_pixels[:, 2].mean()),
        "leaf_brightness": float(brightness),
    }

    values.update(extract_masked_glcm(image, mask))
    pale = extract_pale_features(image, mask)
    values["pale_fraction"] = pale["pale_fraction"]

    if not all(np.isfinite(values[name]) for name in FEATURE_NAMES):
        raise ValueError("Image produced invalid feature values.")

    return values, image, mask, isolated, pale["pale_mask"]
