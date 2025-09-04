import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class MNISTDigitClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        self.x_train = None
        self.x_test = None
        self.y_train = None
        self.y_test = None
        self.x_val = None
        self.y_val = None

    def load_and_preprocess_data(self):
        """Load MNIST dataset and perform preprocessing"""
        print("=== DATA LOADER ===")

        # Load MNIST dataset
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

        print(f"Original training data shape: {x_train.shape}")
        print(f"Original test data shape: {x_test.shape}")
        print(f"Training labels shape: {y_train.shape}")
        print(f"Test labels shape: {y_test.shape}")
        print(f"Pixel value range: {x_train.min()} to {x_train.max()}")

        # Store original data
        self.x_train_orig = x_train
        self.x_test_orig = x_test

        # Create validation split from training data
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=0.1, random_state=42, stratify=y_train
        )

        print(f"\nAfter train/validation split:")
        print(f"Training set: {x_train.shape[0]} samples")
        print(f"Validation set: {x_val.shape[0]} samples")
        print(f"Test set: {x_test.shape[0]} samples")

        # Store split data
        self.x_train = x_train
        self.x_val = x_val
        self.x_test = x_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test

        print("Data loading completed successfully!")
        return x_train, x_val, x_test, y_train, y_val, y_test

    def image_preprocessing(self, x_train, x_val, x_test):
        """Comprehensive image preprocessing pipeline"""
        print("\n=== IMAGE PREPROCESSING ===")

        # Normalize pixel values to [0, 1] range
        x_train_processed = x_train.astype('float32') / 255.0
        x_val_processed = x_val.astype('float32') / 255.0
        x_test_processed = x_test.astype('float32') / 255.0

        # Reshape for CNN input (add channel dimension)
        x_train_processed = x_train_processed.reshape(-1, 28, 28, 1)
        x_val_processed = x_val_processed.reshape(-1, 28, 28, 1)
        x_test_processed = x_test_processed.reshape(-1, 28, 28, 1)

        print(f"Normalized pixel range: {x_train_processed.min():.3f} to {x_train_processed.max():.3f}")
        print(f"Preprocessed training shape: {x_train_processed.shape}")
        print(f"Preprocessed validation shape: {x_val_processed.shape}")
        print(f"Preprocessed test shape: {x_test_processed.shape}")

        # Data augmentation generator for training
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            shear_range=0.1,
            fill_mode='nearest'
        )

        # Validation data generator (no augmentation)
        val_datagen = keras.preprocessing.image.ImageDataGenerator()

        print("Data augmentation setup completed!")
        print("- Rotation: ±10 degrees")
        print("- Width/Height shift: ±10%")
        print("- Zoom: ±10%")
        print("- Shear: ±10%")

        # Store processed data
        self.x_train_processed = x_train_processed
        self.x_val_processed = x_val_processed
        self.x_test_processed = x_test_processed
        self.train_datagen = train_datagen
        self.val_datagen = val_datagen

        return x_train_processed, x_val_processed, x_test_processed, train_datagen, val_datagen

    def build_cnn_model(self):
        """Build CNN model architecture"""
        print("\n=== CNN MODEL ARCHITECTURE ===")

        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.25),

            # Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')  # 10 classes for digits 0-9
        ])

        # Compile model
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Print model architecture
        print("Model Architecture:")
        model.summary()

        # Count parameters
        total_params = model.count_params()
        trainable_params = sum([tf.size(p).numpy() for p in model.trainable_variables])
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

        self.model = model
        return model

    def train_model(self, epochs=15, batch_size=128):
        """Train the CNN model with callbacks"""
        print(f"\n=== MODEL TRAINING ===")
        print(f"Training for {epochs} epochs with batch size {batch_size}")

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=2,
                min_lr=0.0001,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'best_mnist_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        # Training with data augmentation
        train_generator = self.train_datagen.flow(
            self.x_train_processed, self.y_train, batch_size=batch_size
        )

        val_generator = self.val_datagen.flow(
            self.x_val_processed, self.y_val, batch_size=batch_size
        )

        # Train model
        history = self.model.fit(
            train_generator,
            steps_per_epoch=len(self.x_train_processed) // batch_size,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=len(self.x_val_processed) // batch_size,
            callbacks=callbacks,
            verbose=1
        )

        self.history = history
        print("Model training completed!")

        return history

    def evaluate_model(self):
        """Evaluate model performance and generate metrics"""
        print("\n=== MODEL EVALUATION ===")

        # Evaluate on test set
        test_loss, test_accuracy = self.model.evaluate(
            self.x_test_processed, self.y_test, verbose=0
        )

        # Evaluate on validation set
        val_loss, val_accuracy = self.model.evaluate(
            self.x_val_processed, self.y_val, verbose=0
        )

        # Evaluate on training set (subset for efficiency)
        train_subset_idx = np.random.choice(len(self.x_train_processed), 5000, replace=False)
        train_loss, train_accuracy = self.model.evaluate(
            self.x_train_processed[train_subset_idx],
            self.y_train[train_subset_idx],
            verbose=0
        )

        print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

        print(f"\nTraining Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

        # Check for overfitting
        if train_accuracy - val_accuracy > 0.05:
            print("\n⚠️  Warning: Potential overfitting detected!")
        else:
            print("\n✅ Model shows good generalization!")

        return {
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'test_accuracy': test_accuracy,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'test_loss': test_loss
        }

    def generate_confusion_matrix(self):
        """Generate and analyze confusion matrix"""
        print("\n=== CONFUSION MATRIX ANALYSIS ===")

        # Make predictions on test set
        y_pred_proba = self.model.predict(self.x_test_processed, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

        # Generate confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)

        # Calculate per-class metrics
        class_accuracy = cm.diagonal() / cm.sum(axis=1)
        overall_accuracy = np.sum(cm.diagonal()) / np.sum(cm)

        print(f"Overall Test Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
        print("\nPer-class Accuracy:")
        for i in range(10):
            print(f"Digit {i}: {class_accuracy[i]:.4f} ({class_accuracy[i]*100:.1f}%) - {cm.diagonal()[i]}/{cm.sum(axis=1)[i]} correct")

        # Find best and worst performing digits
        best_digit = np.argmax(class_accuracy)
        worst_digit = np.argmin(class_accuracy)
        print(f"\nBest performing digit: {best_digit} ({class_accuracy[best_digit]*100:.1f}% accuracy)")
        print(f"Worst performing digit: {worst_digit} ({class_accuracy[worst_digit]*100:.1f}% accuracy)")

        # Detailed classification report
        print("\nDetailed Classification Report:")
        class_names = [str(i) for i in range(10)]
        report = classification_report(self.y_test, y_pred, target_names=class_names, digits=4)
        print(report)
            # Confusion matrix visualization data
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        print("\nConfusion Matrix (Raw Counts):")
        print("True\\Pred", end="")
        for i in range(10):
            print(f"{i:6d}", end="")
        print()
        for i in range(10):
            print(f"{i:8d}", end="")
            for j in range(10):
                print(f"{cm[i,j]:6d}", end="")
            print()

        # Store results
        self.confusion_matrix = cm
        self.confusion_matrix_normalized = cm_normalized
        self.y_pred = y_pred
        self.class_accuracy = class_accuracy

        return cm, cm_normalized, y_pred, class_accuracy

    def analyze_misclassifications(self, num_examples=5):
        """Analyze misclassified examples"""
        print(f"\n=== MISCLASSIFICATION ANALYSIS ===")

        # Find misclassified examples
        misclassified_idx = np.where(self.y_test != self.y_pred)[0]
        print(f"Total misclassified examples: {len(misclassified_idx)} out of {len(self.y_test)}")

        # Analyze common misclassifications
        misclass_pairs = {}
        for idx in misclassified_idx:
            true_label = self.y_test[idx]
            pred_label = self.y_pred[idx]
            pair = (true_label, pred_label)
            misclass_pairs[pair] = misclass_pairs.get(pair, 0) + 1

        # Sort by frequency
        sorted_pairs = sorted(misclass_pairs.items(), key=lambda x: x[1], reverse=True)

        print("\nMost Common Misclassifications:")
        for i, ((true_label, pred_label), count) in enumerate(sorted_pairs[:10], 1):
            percentage = (count / len(misclassified_idx)) * 100
            print(f"{i:2d}. True: {true_label} → Predicted: {pred_label} | {count:3d} times ({percentage:.1f}%)")

        return misclassified_idx, misclass_pairs

    def predict_digit(self, image):
        """Predict a single digit image"""
        # Ensure proper shape and preprocessing
        if image.shape == (28, 28):
            image = image.reshape(1, 28, 28, 1)
        elif image.shape == (28, 28, 1):
            image = image.reshape(1, 28, 28, 1)

        # Normalize if needed
        if image.max() > 1:
            image = image.astype('float32') / 255.0

        # Make prediction
        prediction = self.model.predict(image, verbose=0)
        predicted_digit = np.argmax(prediction[0])
        confidence = np.max(prediction[0])

        return predicted_digit, confidence, prediction[0]

    def save_model(self, filepath='mnist_digit_classifier.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"\nModel saved to {filepath}")

    def load_model(self, filepath='mnist_digit_classifier.h5'):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return

        print("\n=== TRAINING HISTORY VISUALIZATION ===")

        # Plot training & validation accuracy
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)

        # Plot training & validation loss
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

        # Print final metrics
        final_train_acc = self.history.history['accuracy'][-1]
        final_val_acc = self.history.history['val_accuracy'][-1]
        final_train_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history['val_loss'][-1]

        print(f"Final Training Accuracy: {final_train_acc:.4f}")
        print(f"Final Validation Accuracy: {final_val_acc:.4f}")
        print(f"Final Training Loss: {final_train_loss:.4f}")
        print(f"Final Validation Loss: {final_val_loss:.4f}")

def main():
    """Main execution function - Complete Pipeline"""
    print("MNIST HANDWRITTEN DIGIT CLASSIFIER - COMPLETE SYSTEM")
    print("="*60)

    # Initialize classifier
    classifier = MNISTDigitClassifier()

    # 1. Data Loading
    x_train, x_val, x_test, y_train, y_val, y_test = classifier.load_and_preprocess_data()

    # 2. Image Preprocessing
    x_train_proc, x_val_proc, x_test_proc, train_gen, val_gen = classifier.image_preprocessing(
        x_train, x_val, x_test
    )

    # 3. Build CNN Model
    model = classifier.build_cnn_model()

    # 4. Train Model
    print("\nStarting training... This may take a few minutes.")
    history = classifier.train_model(epochs=10, batch_size=128)  # Reduced epochs for demo

    # 5. Evaluate Model
    metrics = classifier.evaluate_model()

    # 6. Generate Confusion Matrix
    cm, cm_norm, y_pred, class_acc = classifier.generate_confusion_matrix()

    # 7. Analyze Misclassifications
    misclass_idx, misclass_pairs = classifier.analyze_misclassifications()

    # 8. Save Model
    classifier.save_model()

    # 9. Test with Random Examples
    print("\n=== TESTING WITH RANDOM EXAMPLES ===")

    # Test with 5 random test images
    test_indices = np.random.choice(len(x_test), 5, replace=False)

    for i, idx in enumerate(test_indices, 1):
        image = x_test[idx]
        true_label = y_test[idx]

        predicted_digit, confidence, probabilities = classifier.predict_digit(image)

        print(f"\nTest Example {i}:")
        print(f"True Label: {true_label}")
        print(f"Predicted: {predicted_digit}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
        print(f"Correct: {'✅' if predicted_digit == true_label else '❌'}")

    # 10. Summary
    print("\n" + "="*60)
    print("MNIST DIGIT CLASSIFIER - SYSTEM COMPLETE!")
    print("All deliverables successfully created:")
    print("✓ Data Loader - MNIST dataset loaded and preprocessed")
    print("✓ CNN Model - Deep learning architecture built and trained")
    print("✓ Image Preprocessing - Normalization and augmentation pipeline")
    print("✓ Confusion Matrix - Comprehensive classification analysis")
    print("✓ Python Implementation - Complete end-to-end system")

    print(f"\nFinal Performance Summary:")
    print(f"Test Accuracy: {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)")
    print(f"Model Parameters: {model.count_params():,}")
    print(f"Total Test Samples: {len(y_test):,}")
    print(f"Correctly Classified: {np.sum(y_pred == y_test):,}")
    print(f"Misclassified: {len(misclass_idx):,}")

if __name__ == "__main__":
    main()

# Additional utility functions

def create_prediction_interface(classifier):
    """Create an interface for predicting custom digit images"""
    def predict_custom_image(image_array):
        """Predict digit from custom image array"""
        if len(image_array.shape) == 2:  # Grayscale image
            # Ensure it's 28x28
            if image_array.shape != (28, 28):
                from skimage.transform import resize
                image_array = resize(image_array, (28, 28), anti_aliasing=True)

            predicted_digit, confidence, probabilities = classifier.predict_digit(image_array)

            print(f"Predicted Digit: {predicted_digit}")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
            print("All probabilities:")
            for i, prob in enumerate(probabilities):
                print(f"  Digit {i}: {prob:.4f} ({prob*100:.1f}%)")

            return predicted_digit, confidence
        else:
            print("Error: Image must be grayscale (2D array)")
            return None, None

    return predict_custom_image

def analyze_model_performance(classifier):
    """Detailed performance analysis"""
    print("\n=== DETAILED PERFORMANCE ANALYSIS ===")

    # Calculate additional metrics
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        classifier.y_test, classifier.y_pred, average=None
    )

    # Create performance DataFrame
    performance_df = pd.DataFrame({
        'Digit': range(10),
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support,
        'Accuracy': classifier.class_accuracy
    })

    print("\nPer-Digit Performance Metrics:")
    print(performance_df.round(4))

    # Overall metrics
    macro_avg_precision = np.mean(precision)
    macro_avg_recall = np.mean(recall)
    macro_avg_f1 = np.mean(f1)

    print(f"\nMacro Average Metrics:")
    print(f"Precision: {macro_avg_precision:.4f}")
    print(f"Recall: {macro_avg_recall:.4f}")
    print(f"F1-Score: {macro_avg_f1:.4f}")

    return performance_df

# Example of how to use with custom images
def example_custom_prediction():
    """Example of how to use the classifier with custom images"""
    print("\n=== CUSTOM IMAGE PREDICTION EXAMPLE ===")

    # Create a sample digit-like image (simple 7)
    custom_image = np.zeros((28, 28))
    # Draw a simple "7"
    custom_image[5:8, 5:25] = 1.0  # Top horizontal line
    custom_image[8:25, 20:23] = 1.0  # Diagonal line

    print("Example: Predicting a hand-drawn '7'")
    print("Custom image shape:", custom_image.shape)
    print("Custom image pixel range:", custom_image.min(), "to", custom_image.max())

    # Note: In real use, you would load the trained classifier first
    # classifier = MNISTDigitClassifier()
    # classifier.load_model('mnist_digit_classifier.h5')
    # predicted_digit, confidence = classifier.predict_digit(custom_image)

    return custom_image