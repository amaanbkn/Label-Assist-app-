import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os
import pickle

# --- CONFIGURATION ---
IMAGE_DIR = 'images/'
LABEL_FILE = 'labels.csv'
FEATURE_FILE = 'features.pkl'  # The new file we will create

# --- 1. SET UP THE PRE-TRAINED MODEL ---

# Load a pre-trained ResNet18 model
# We use `weights=models.ResNet18_Weights.DEFAULT` for the latest trained version
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# The "feature vector" is the input to the final classification layer.
# We're going to "chop off" that last layer.
# 'model.fc' is the final layer. We replace it with an "Identity" layer that just passes the data through.
model.fc = nn.Identity()

# Set the model to "evaluation" mode. This turns off things like dropout.
model.eval()

# --- 2. SET UP IMAGE TRANSFORMATIONS ---

# Images need to be in a specific format for ResNet:
# 1. Resized to 224x224 pixels
# 2. Converted to a PyTorch Tensor
# 3. Normalized with specific mean and standard deviation values
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- 3. DEFINE THE EXTRACTION FUNCTION ---

def get_features(image_path):
    """Extracts a 512-dimension feature vector from a single image."""
    try:
        # Open the image
        img = Image.open(image_path).convert('RGB')
        
        # Apply the transformations
        img_t = preprocess(img)
        
        # Add a "batch" dimension (ResNet expects a batch of images)
        batch_t = torch.unsqueeze(img_t, 0)
        
        # Turn off gradient calculations (saves memory and computation)
        with torch.no_grad():
            # Feed the image to the model
            features = model(batch_t)
            
        # `features` is our 512-dimension vector. We "squeeze" it to remove the batch dimension
        # and convert it to a simple NumPy array.
        return features.squeeze().numpy()
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

# --- 4. MAIN SCRIPT LOGIC ---

print("Starting feature extraction... This may take a few minutes.")

# Load your existing labels
labels_df = pd.read_csv(LABEL_FILE)
# Create a dictionary to easily look up labels by image path
label_map = pd.Series(labels_df.label.values, index=labels_df.image).to_dict()

all_image_files = [
    os.path.join(IMAGE_DIR, f) for f in os.listdir(IMAGE_DIR) 
    if f.endswith(('.png', '.jpg', '.jpeg'))
]

# This list will hold all our data
feature_data = []

for i, image_path in enumerate(all_image_files):
    # Print progress
    print(f"Processing image {i+1} / {len(all_image_files)}: {image_path}")
    
    # Get the 512-number vector
    features = get_features(image_path)
    
    if features is not None:
        # Get the label you already created (or 'unlabeled' if it's not in the CSV)
        label = label_map.get(image_path, 'unlabeled')
        
        # Add all the data to our list
        feature_data.append({
            'image_path': image_path,
            'features': features,
            'label': label
        })

# --- 5. SAVE THE RESULTS ---

# Now we save our 'feature_data' list to a file using pickle.
# 'wb' means "write binary"
with open(FEATURE_FILE, 'wb') as f:
    pickle.dump(feature_data, f)

print(f"\n✅ Success! All features extracted and saved to '{FEATURE_FILE}'.")
print(f"Total images processed: {len(feature_data)}")