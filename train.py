import os
import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from dotenv import load_dotenv

# Load environment variables (optional for training, but good practice)
load_dotenv()

# --- CONFIGURATION ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 1e-4
DATASET_DIR = "dataset_crops"  # Ensure this matches your folder name

def train_spinal_model():
    print("🚀 Initializing ResNet50V2 Model Training...")
    
    # 1. Check if dataset exists
    if not os.path.exists(DATASET_DIR):
        print(f"❌ Error: '{DATASET_DIR}' folder not found. Please unzip your dataset here.")
        return

    # 2. Data Generators
    train_datagen = ImageDataGenerator(
        rescale=1./255, 
        rotation_range=20, 
        zoom_range=0.2, 
        horizontal_flip=True, 
        fill_mode='nearest'
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    print("   Loading Training Data...")
    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    
    print("   Loading Validation Data...")
    val_gen = test_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'test'),
        target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )

    # 3. Model Architecture
    base_model = ResNet50V2(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    base_model.trainable = False 

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(train_gen.num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    # 4. Training
    print("🔥 Starting Training Loop...")
    model.fit(
        train_gen, validation_data=val_gen, epochs=EPOCHS,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
            ReduceLROnPlateau(factor=0.2, patience=3)
        ], verbose=1
    )
    
    # Save Model Locally
    model.save("spinal_lesion_model_v1.keras")
    print("✅ Model saved as 'spinal_lesion_model_v1.keras'")

if __name__ == "__main__":
    train_spinal_model()