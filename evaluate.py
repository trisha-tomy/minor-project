import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
DATASET_DIR = "dataset_crops"
MODEL_PATH = "spinal_lesion_model_v1.keras"

def evaluate_model():
    print(f"🔍 Loading model from {MODEL_PATH}...")
    
    if not os.path.exists(MODEL_PATH):
        print("❌ Model file not found. Please run train.py first.")
        return

    model = load_model(MODEL_PATH)

    # Test Data Generator (Rescale only, no augmentation)
    test_datagen = ImageDataGenerator(rescale=1./255)

    print("📂 Loading Test Data...")
    test_gen = test_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'test'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False  # IMPORTANT: Keep order for confusion matrix
    )

    # 1. Standard Evaluation (Loss & Accuracy)
    print("\n📉 Running Evaluation...")
    loss, accuracy = model.evaluate(test_gen, verbose=1)
    print("="*40)
    print(f"✅ FINAL TEST ACCURACY: {accuracy * 100:.2f}%")
    print(f"📉 FINAL TEST LOSS:     {loss:.4f}")
    print("="*40)

    # 2. Detailed Report (Precision, Recall, F1-Score)
    print("\n📊 Generating Classification Report...")
    y_pred = model.predict(test_gen, verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Get true labels
    true_classes = test_gen.classes
    class_labels = list(test_gen.class_indices.keys())

    # Print Report
    report = classification_report(true_classes, y_pred_classes, target_names=class_labels)
    print("\n" + report)

    # 3. Confusion Matrix
    print("🧩 Confusion Matrix:")
    cm = confusion_matrix(true_classes, y_pred_classes)
    print(cm)

if __name__ == "__main__":
    evaluate_model()