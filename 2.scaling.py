import os
# Corrected paths
train_dir = r"C:\Users\Admin\Desktop\Project\FacialExpressionRecognitionSystem\DataSets\train"
test_dir = r"C:\Users\Admin\Desktop\Project\FacialExpressionRecognitionSystem\DataSets\test"

# Function to load images and labels
def load_images_from_directory(directory):
    images = []
    labels = []
    
    for label in os.listdir(directory):
        class_dir = os.path.join(directory, label)
        for file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, file)
            if os.path.isfile(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (48, 48))
                    images.append(img)
                    labels.append(label)
    return np.array(images), np.array(labels)

# Load training data
X, y = load_images_from_directory(train_dir)
print(f"Loaded: {X.shape[0]} images. Shape: {X.shape[1:]}")

# Normalize and reshape for CNN input
X = X.astype("float32") / 255.0
X = X.reshape(-1, 48, 48, 1)