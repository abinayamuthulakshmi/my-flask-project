"""
Real MobileNetV2 transfer-learning training & evaluation script for AgriSmart AI.

Expected dataset directory layout (crop-wise disease folders):
    dataset/
      train/
        Rice___Healthy/
        Rice___Leaf_Blast/
        Tomato___Healthy/
        Tomato___Early_blight/
        ...
      val/   (optional; if omitted, an 80/20 stratified split is created automatically)

Outputs saved to `models/`:
  - agrismart_mobilenetv2.keras
  - class_indices.json
  - evaluation_metrics.json
  - confusion_matrix.png
  - training_history.png
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from config import Config


def build_mobilenetv2_model(num_classes: int, image_size: tuple[int, int] = (224, 224)) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2 transfer-learning classifier with data augmentation."""
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.1),
    ], name="leaf_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="AgriSmart_MobileNetV2")
    return model, base_model


def train_and_evaluate(dataset_dir: Path, epochs: int = 12, fine_tune_epochs: int = 5, batch_size: int = 32) -> None:
    """Train MobileNetV2 on crop-wise disease folders and save model + metrics."""
    output_dir = Config.BASE_DIR / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dir = dataset_dir / "train" if (dataset_dir / "train").is_dir() else dataset_dir
    val_dir = dataset_dir / "val" if (dataset_dir / "val").is_dir() else None

    if val_dir:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, image_size=Config.IMAGE_SIZE, batch_size=batch_size, label_mode="int", shuffle=True, seed=42
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir, image_size=Config.IMAGE_SIZE, batch_size=batch_size, label_mode="int", shuffle=False
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=0.2, subset="training", seed=42,
            image_size=Config.IMAGE_SIZE, batch_size=batch_size, label_mode="int"
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir, validation_split=0.2, subset="validation", seed=42,
            image_size=Config.IMAGE_SIZE, batch_size=batch_size, label_mode="int", shuffle=False
        )

    class_names = train_ds.class_names
    class_indices = {str(idx): name for idx, name in enumerate(class_names)}

    # Compute balanced class weights so smaller classes (e.g., Cotton, Chilli) are learned fairly
    train_labels = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
    raw_weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=train_labels)
    class_weight = {i: float(np.clip(w, 0.5, 3.0)) for i, w in enumerate(raw_weights)}

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    model, base_model = build_mobilenetv2_model(len(class_names), Config.IMAGE_SIZE)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Fine-tune top MobileNetV2 layers
    if fine_tune_epochs > 0:
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weight,
            callbacks=callbacks,
        )
    else:
        history_ft = None

    model.save(output_dir / "agrismart_mobilenetv2.keras")
    (output_dir / "class_indices.json").write_text(json.dumps(class_indices, indent=2), encoding="utf-8")

    # Export quantized TFLite model for Offline Disease Detection
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        (output_dir / "agrismart_mobilenetv2.tflite").write_bytes(tflite_model)
    except Exception as tflite_err:
        print("Warning: TFLite export skipped:", tflite_err)

    # Evaluate using accuracy, precision, recall, F1-score, and confusion matrix
    y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    y_prob = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    accuracy = float(np.mean(y_true == y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    metrics_payload = {
        "accuracy": round(accuracy, 4),
        "weighted_precision": round(float(precision), 4),
        "weighted_recall": round(float(recall), 4),
        "weighted_f1": round(float(f1), 4),
        "classes": class_names,
        "classification_report": report,
    }
    (output_dir / "evaluation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(class_names) * 0.6), max(6, len(class_names) * 0.5)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("AgriSmart AI - MobileNetV2 Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # Plot training curves
    acc_hist = history_head.history["accuracy"] + (history_ft.history["accuracy"] if history_ft else [])
    val_acc_hist = history_head.history["val_accuracy"] + (history_ft.history["val_accuracy"] if history_ft else [])
    plt.figure(figsize=(8, 5))
    plt.plot(acc_hist, label="Train Accuracy")
    plt.plot(val_acc_hist, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("AgriSmart AI - Training & Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150)
    plt.close()

    print(f"Training complete. Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AgriSmart AI MobileNetV2 model")
    parser.add_argument("--dataset", required=True, help="Path to crop-wise disease dataset folder")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_and_evaluate(Path(args.dataset), args.epochs, args.fine_tune_epochs, args.batch_size)

