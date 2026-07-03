# Load and preprocess test data
X_test, y_test_raw = load_images_from_directory(test_dir)

# Normalize and reshape
X_test = X_test.astype("float32") / 255.0
X_test = X_test.reshape(-1, 48, 48, 1)

# Encode test labels to match training
y_test_encoded = le.transform(y_test_raw)
y_test_categorical = to_categorical(y_test_encoded)