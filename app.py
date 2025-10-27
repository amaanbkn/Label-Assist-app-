import streamlit as st
import pandas as pd
import os
import pickle
import numpy as np
import zipfile
import io
import time # To measure feature extraction time

# --- AI & Image Processing Imports ---
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.linear_model import LogisticRegression
from skactiveml.classifier import SklearnClassifier
from skactiveml.pool import UncertaintySampling
from skactiveml.utils import MISSING_LABEL

# --- CONFIGURATION ---
SEED_SIZE = 10 # Number of images to label randomly before AI starts helping

# --- FEATURE EXTRACTION LOGIC (Integrated) ---
@st.cache_resource # Cache the model loading
def load_feature_model():
    """Loads the pre-trained ResNet18 model for feature extraction."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model.eval()
    return model

@st.cache_data # Cache the preprocessing steps
def get_preprocess_transform():
    """Returns the image preprocessing transform for ResNet."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

@st.cache_data(show_spinner="Extracting features from images...")
def extract_features_from_zip(_uploaded_zip_file, _model, _preprocess):
    """
    Extracts features from all images within an uploaded zip file.
    Uses _variable names to indicate they affect the cache based on identity/content.
    """
    feature_data = []
    # Use a more robust temporary directory strategy if deploying
    temp_dir = os.path.join(".", "temp_images") # Create in current dir
    os.makedirs(temp_dir, exist_ok=True)

    image_paths_in_zip = []

    try:
        # Ensure the file pointer is at the beginning if it's an InMemoryUploadedFile
        if hasattr(_uploaded_zip_file, 'seek'):
            _uploaded_zip_file.seek(0)

        with zipfile.ZipFile(_uploaded_zip_file, 'r') as zip_ref:
            # Extract only image files to a temporary directory
            for member in zip_ref.namelist():
                # Basic filtering for common image types and avoiding macOS resource forks
                if member.lower().endswith(('.png', '.jpg', '.jpeg')) and not member.startswith('__MACOSX'):
                    # Prevent path traversal vulnerabilities and handle directory entries
                    filename = os.path.basename(member)
                    if not filename: continue # Skip directory entries themselves

                    # Define target path within the temp directory
                    target_path = os.path.join(temp_dir, filename)

                    # Handle potential duplicate filenames robustly
                    counter = 0
                    base, ext = os.path.splitext(target_path)
                    while os.path.exists(target_path):
                        counter += 1
                        target_path = f"{base}_{counter}{ext}"

                    # Extract file safely
                    try:
                        # Ensure the target directory exists (it should, but double-check)
                        os.makedirs(os.path.dirname(target_path), exist_ok=True)
                        with zip_ref.open(member) as source, open(target_path, "wb") as target:
                            target.write(source.read())
                        image_paths_in_zip.append(target_path) # Store the actual path where it was saved
                    except Exception as extraction_error:
                        st.warning(f"Could not extract {member}: {extraction_error}")

        # Now process the extracted images
        total_extracted = len(image_paths_in_zip)
        if total_extracted == 0:
            st.error("No image files (.png, .jpg, .jpeg) found or extracted from the zip archive.")
            return [] # Return empty list if no images extracted

        progress_bar = st.progress(0.0, text="Extracting features (0/0)...")
        start_time = time.time()

        for i, image_path in enumerate(image_paths_in_zip):
            try:
                # Open image and ensure it's RGB
                img = Image.open(image_path).convert('RGB')
                img_t = _preprocess(img)
                batch_t = torch.unsqueeze(img_t, 0)

                with torch.no_grad():
                    features = _model(batch_t)

                feature_data.append({
                    'image_path': os.path.normpath(image_path), # Normalize path for consistency
                    'features': features.squeeze().numpy(),
                    'label': 'unlabeled', # Default label
                    'label_int': MISSING_LABEL
                })
            except Exception as e:
                st.warning(f"Could not process {os.path.basename(image_path)}: {e}")

            # Update progress bar
            progress_percent = (i + 1) / total_extracted
            elapsed_time = time.time() - start_time
            est_total_time = (elapsed_time / (i + 1)) * total_extracted if (i + 1) > 0 else 0
            remaining_time = max(0, est_total_time - elapsed_time) # Ensure non-negative remaining time
            progress_text = f"Extracting features ({i+1}/{total_extracted}). Est. remaining: {remaining_time:.0f}s"
            # Check if progress_bar still exists (might be cleared by rerun)
            try:
                progress_bar.progress(progress_percent, text=progress_text)
            except Exception: # Handle potential errors if the element is gone
                pass

    except zipfile.BadZipFile:
        st.error("Invalid or corrupted zip file.")
        feature_data = [] # Ensure feature_data is empty on error
    except Exception as e:
        st.error(f"An error occurred during zip processing: {e}")
        feature_data = []
    finally:
        # Clean up temporary directory (Optional: Keep for debugging if needed)
        # Consider more robust cleanup, e.g., using tempfile module if needed
        # import shutil
        # if os.path.exists(temp_dir):
        #    try:
        #        shutil.rmtree(temp_dir)
        #    except Exception as cleanup_error:
        #        st.warning(f"Could not delete temp folder {temp_dir}: {cleanup_error}")
        if 'progress_bar' in locals(): # Check if progress_bar was created
            try:
                progress_bar.empty() # Remove progress bar after completion or error
            except Exception:
                pass

    return feature_data


# --- CORE APP LOGIC ---

def initialize_app_state(uploaded_file, user_classes):
    """Initializes session state based on uploaded file and user classes."""
    st.sidebar.info("Attempting initialization...")

    # Check if already initialized and if the uploaded file or classes have changed
    if 'app_initialized' in st.session_state:
        # Compare file content using size and name as proxy, or use hashing for more robustness
        current_file_id = f"{uploaded_file.name}-{uploaded_file.size}"
        if (st.session_state.get('uploaded_file_id') == current_file_id and
            st.session_state.get('classes') == user_classes):
            st.sidebar.warning("Already initialized with same data.")
            return True # Already initialized with same data

    # Proceed with initialization
    st.sidebar.warning("Clearing previous state...")
    # Selectively clear relevant keys instead of full clear if needed
    keys_to_reset = list(st.session_state.keys()) # Get all keys
    for key in keys_to_reset:
        # Avoid clearing keys related to Streamlit internals if necessary
        # For simplicity, clear everything related to the app's logic
        if not key.startswith("_"): # Basic check, might need refinement
            del st.session_state[key]


    # Load the feature extraction model
    try:
        feature_model = load_feature_model()
        preprocess_transform = get_preprocess_transform()
        st.sidebar.info("Models loaded.")
    except Exception as e:
        st.sidebar.error(f"Error loading models: {e}")
        return False

    # Extract features (will use cache if file hasn't changed *in this session*)
    try:
        st.sidebar.info("Starting feature extraction...")
        feature_data = extract_features_from_zip(uploaded_file, feature_model, preprocess_transform)
        st.sidebar.info(f"Feature extraction complete. Found {len(feature_data)} features.")
    except Exception as e:
        st.sidebar.error(f"Error during feature extraction: {e}")
        return False

    if not feature_data:
        st.sidebar.error("No features extracted or extraction failed.")
        st.error("No valid images found in the zip file or feature extraction failed.")
        st.session_state.app_initialized = False # Mark as failed
        return False # Initialization failed

    # --- If we reach here, extraction was successful ---
    st.sidebar.info("Populating session state...")
    st.session_state.feature_data = feature_data
    # Normalize paths when creating the dictionary and list
    st.session_state.feature_dict = {os.path.normpath(item['image_path']): item for item in feature_data}
    st.session_state.image_files = [os.path.normpath(item['image_path']) for item in feature_data]
    st.session_state.classes = user_classes
    st.session_state.label_to_int = {label: i for i, label in enumerate(user_classes)}
    st.session_state.int_to_label = {i: label for i, label in enumerate(user_classes)}

    # Initialize labels DataFrame (in memory, not from file)
    st.session_state.labels_df = pd.DataFrame(columns=['image', 'label'])

    # Initialize AI model and query strategy
    st.session_state.classifier = SklearnClassifier(
        LogisticRegression(random_state=1, class_weight='balanced'), # Added class_weight
        classes=list(range(len(user_classes))),
        missing_label=MISSING_LABEL
    )
    st.session_state.query_strategy = UncertaintySampling(method='entropy', random_state=1)

    st.session_state.current_image_path = None # Will be set by get_next_image_smart
    st.session_state.app_initialized = True # Mark as initialized
    st.session_state.uploaded_file_id = f"{uploaded_file.name}-{uploaded_file.size}" # Store identifier
    st.sidebar.success("Initialization sequence complete!")
    st.success(f"Initialization complete! Found {len(st.session_state.image_files)} images.")
    return True


def get_next_image_smart():
    if not st.session_state.get('app_initialized'): return None
    if not st.session_state.get('image_files'): return None

    # Use normalized paths consistently
    labeled_image_paths_df = {os.path.normpath(p) for p in st.session_state.labels_df['image'].unique()}
    all_image_paths = st.session_state.image_files # Already normalized during init

    # Identify unlabeled image paths using the stored paths
    unlabeled_image_paths = [p for p in all_image_paths if p not in labeled_image_paths_df]

    # Debug: Check count of unlabeled images
    # st.sidebar.write("Debug: Unlabeled found:", len(unlabeled_image_paths))

    if not unlabeled_image_paths:
        return None # All images are labeled

    labeled_count = len(labeled_image_paths_df)

    if labeled_count < SEED_SIZE:
        st.session_state.is_ai_active = False
        # Ensure we pick from the filtered unlabeled list
        return np.random.choice(unlabeled_image_paths)
    else:
        st.session_state.is_ai_active = True

        # Ensure feature_dict is populated before accessing features
        if not st.session_state.feature_dict:
            st.error("Feature dictionary is empty. Cannot proceed.")
            return None

        # Prepare data for scikit-activeml
        try:
            # Ensure paths used here match the (normalized) keys in feature_dict
            X_features = np.array([st.session_state.feature_dict[p]['features'] for p in all_image_paths])
            y_labels = np.array([st.session_state.feature_dict[p]['label_int'] for p in all_image_paths], dtype=int) # Ensure integer type
        except KeyError as e:
            st.error(f"Error accessing feature data for path: {e}. Data might be inconsistent (check path normalization).")
            return np.random.choice(unlabeled_image_paths) # Fallback
        except Exception as e:
            st.error(f"Error preparing feature data: {e}")
            return np.random.choice(unlabeled_image_paths) # Fallback

        # Update y_labels based on the DataFrame (most recent labels)
        # Ensure paths in df_label_map are also normalized if needed
        df_label_map = pd.Series(st.session_state.labels_df['label'].values,
                                index=st.session_state.labels_df['image'].apply(os.path.normpath)).to_dict() # Normalize index here too
        label_to_int = st.session_state.label_to_int

        for i, path in enumerate(all_image_paths): # all_image_paths are normalized
            if path in df_label_map:
                y_labels[i] = label_to_int.get(df_label_map[path], MISSING_LABEL)
            elif path not in labeled_image_paths_df: # Explicitly mark as missing if not currently in labeled set
                y_labels[i] = MISSING_LABEL
            # If path is in labeled_image_paths_df but not df_label_map, something is wrong,
            # but it should retain its initial MISSING_LABEL or previously set label_int

        # Check if we have at least one sample for at least two classes
        unique_labels_in_y = set(y for y in y_labels if y != MISSING_LABEL)

        if len(unique_labels_in_y) >= 2: # Need at least two classes to train
            try:
                st.session_state.classifier.fit(X_features, y_labels)
            except Exception as e:
                st.warning(f"Training skipped: {e}. Need labels for at least 2 classes.")
                return np.random.choice(unlabeled_image_paths) # Fallback
        else:
            st.info("AI waiting for labels from at least two different classes...")
            return np.random.choice(unlabeled_image_paths) # Fallback

        # Identify unlabeled indices based on the updated y_labels
        unlabeled_indices = [i for i, label in enumerate(y_labels) if label == MISSING_LABEL]

        if not unlabeled_indices: return None # Double check if any unlabeled left

        X_cand = X_features[unlabeled_indices]

        try:
            # Provide X and y to the query method for strategies that might need them
            query_result_idx_in_unlabeled = st.session_state.query_strategy.query(
                X_cand=X_cand, clf=st.session_state.classifier, X=X_features, y=y_labels, batch_size=1
            )
            # Ensure the result index is within bounds
            if not query_result_idx_in_unlabeled or query_result_idx_in_unlabeled[0] >= len(unlabeled_indices):
                st.error("Query strategy returned an invalid index. Falling back to random.")
                return np.random.choice(unlabeled_image_paths)

            original_index = unlabeled_indices[query_result_idx_in_unlabeled[0]]
            # Return the normalized path
            return all_image_paths[original_index]
        except IndexError:
            st.error("Index error during query. Falling back to random selection.")
            return np.random.choice(unlabeled_image_paths) # Fallback on index error
        except Exception as e:
            st.error(f"Error during query: {e}. Falling back to random selection.")
            return np.random.choice(unlabeled_image_paths)


def save_label(image_path, label):
    # Debug print added previously, can be removed if buttons work
    # st.sidebar.info(f"Saving label: '{label}' for image: {os.path.basename(image_path)}")

    if not st.session_state.get('app_initialized'): return

    # Use normalized path for saving in DataFrame
    normalized_path = os.path.normpath(image_path)

    new_row = pd.DataFrame({'image': [normalized_path], 'label': [label]})
    st.session_state.labels_df = pd.concat(
        [st.session_state.labels_df, new_row],
        ignore_index=True
    ).drop_duplicates(subset=['image'], keep='last') # Keep only the last label for an image

    # Update label_int in feature_dict using the *normalized* path key
    label_to_int = st.session_state.label_to_int
    if normalized_path in st.session_state.feature_dict:
        st.session_state.feature_dict[normalized_path]['label_int'] = label_to_int.get(label, MISSING_LABEL)
        st.session_state.feature_dict[normalized_path]['label'] = label
    else:
       st.warning(f"Normalized path {normalized_path} not found in feature dictionary during save.")


# --- STREAMLIT APP UI ---

st.set_page_config(layout="wide") # Use wider layout
st.title("🚀 Label-Assist MVP")

# --- Setup Column ---
with st.sidebar:
    st.header("⚙️ Setup")
    uploaded_zip = st.file_uploader("1. Upload Image Zip File", type=['zip'], key="zip_uploader")

    class_input = st.text_input("2. Enter Class Labels (comma-separated)",
                                placeholder="e.g., Cat, Dog, Bird", key="class_input")

    # Disable button if no file or no classes entered
    start_disabled = not uploaded_zip or not class_input.strip()
    start_button = st.button("Start Labeling Session", disabled=start_disabled, key="start_button")

    st.divider()
    # Display progress and download only if initialized
    if st.session_state.get('app_initialized'):
        st.header("📊 Progress")
        total_images = len(st.session_state.get('image_files', []))
        # Ensure labels_df exists before trying to access it
        labeled_count = 0
        if 'labels_df' in st.session_state and not st.session_state.labels_df.empty:
            # Count unique normalized paths
            labeled_count = len(st.session_state.labels_df['image'].apply(os.path.normpath).unique())

        st.write(f"{labeled_count} / {total_images} images labeled")
        if total_images > 0:
            # Ensure progress value is valid
            progress_val = min(labeled_count / total_images, 1.0) if total_images > 0 else 0.0
            st.progress(progress_val)

        ai_status = "Active ✅" if st.session_state.get('is_ai_active', False) else "Initializing..."
        st.metric(label="AI Status", value=ai_status)

        st.divider()
        st.header("💾 Download Labels")
        # Ensure labels_df exists before converting to CSV
        if 'labels_df' in st.session_state and not st.session_state.labels_df.empty:
            # Use the DataFrame which now contains normalized paths
            csv_df = st.session_state.labels_df.copy()
            # Optionally convert temp path back to original relative path if needed
            # For simplicity, downloading with temp path for now
            csv = csv_df.to_csv(index=False).encode('utf-8')
            st.download_button(
               label="Download labels.csv",
               data=csv,
               file_name='labels.csv',
               mime='text/csv',
               key="download_button"
            )
        else:
            st.button("Download labels.csv", disabled=True, key="download_button_disabled") # Show disabled button

# --- Main Labeling Area ---
# Handle initialization when the button is clicked
if start_button:
    user_classes = [c.strip() for c in class_input.split(',') if c.strip()]
    if len(user_classes) < 2:
        st.sidebar.error("Please enter at least two class labels.")
    else:
        # Pass the actual uploaded file object
        if initialize_app_state(uploaded_zip, user_classes):
            st.rerun() # Rerun to start labeling after successful initialization
        # else: # Initialization failed, error already shown

# --- Labeling Interface (only run if initialized and not finished) ---
if st.session_state.get('app_initialized'):
    current_image_path = get_next_image_smart() # Gets normalized path

    if current_image_path:
        # --- Form Start ---
        # Define a unique key for the form based on the normalized image path's base name
        form_key = f"label_form_{os.path.basename(current_image_path)}"
        with st.form(key=form_key):
            # --- Inside the Form ---
            col1, col2 = st.columns([3, 1]) # Image column wider than label column

            with col1:
                try:
                    img = Image.open(current_image_path) # Use normalized path
                    st.image(img, use_container_width=True)
                    st.caption(f"Labeling: {os.path.basename(current_image_path)}") # Show basename
                except FileNotFoundError:
                    st.error(f"Image file not found: {current_image_path}. Path might be invalid or file deleted. Please restart.")
                    st.stop()
                except Exception as e:
                    st.error(f"Could not load image: {os.path.basename(current_image_path)}. Error: {e}")
                    # Provide an option to skip or attempt reload
                    if st.button("Skip This Image"):
                         # Add placeholder label to prevent re-selection, or handle differently
                         save_label(current_image_path, "SKIPPED_ERROR") # Use a special label
                         st.rerun()
                    st.stop()

            with col2:
                st.write("**Select Label:**")
                # --- Radio Button inside Form ---
                radio_key = f"radio_selector_{os.path.basename(current_image_path)}"

                # Determine Default Index
                default_label = st.session_state.classes[0]
                # Check using normalized path
                if current_image_path in st.session_state.labels_df['image'].apply(os.path.normpath).values:
                    # Filter df using normalized path to get last label
                    last_label_df = st.session_state.labels_df[st.session_state.labels_df['image'].apply(os.path.normpath) == current_image_path]
                    if not last_label_df.empty:
                         last_label_for_image = last_label_df['label'].iloc[-1]
                         if last_label_for_image in st.session_state.classes:
                             default_label = last_label_for_image
                try:
                    default_index = st.session_state.classes.index(default_label)
                except ValueError:
                    default_index = 0

                # Radio button - its state is captured by the form
                chosen_label_in_form = st.radio(
                    "Labels",
                    st.session_state.classes,
                    key=radio_key,
                    index=default_index,
                    label_visibility="collapsed"
                )

            # --- Form Submit Button ---
            submitted = st.form_submit_button("Submit Label")

            # --- Process Form Submission ---
            if submitted:
                # Value is read *after* submission
                label_to_save = chosen_label_in_form
                # st.sidebar.info(f"Form Submitted! Saving: '{label_to_save}'") # Optional Debug
                save_label(current_image_path, label_to_save) # Pass normalized path
                st.rerun() # Rerun to get the next image
        # --- Form End ---

    elif len(st.session_state.get('image_files', [])) > 0:
        # This state means initialization happened, but get_next_image returned None
        st.success("🎉 All images have been labeled!")
        st.balloons()
        st.write("Final Labels Overview:")
        if 'labels_df' in st.session_state: # Check df exists
            st.dataframe(st.session_state.labels_df) # Shows df with normalized paths
    else:
        # This state means initialization failed or no images were found initially
        st.info("Please upload a valid zip file and define labels in the sidebar to begin.")

# Fallback for initial state or after session clear
elif not st.session_state.get('app_initialized'):
    st.info("Upload a zip file and define your class labels in the sidebar to start.")