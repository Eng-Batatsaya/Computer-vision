"""Flower image classification using a custom CNN and EfficientNetB0."""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Model, layers


IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 4
SEED = 42


def load_flower_data():
    source = (
        "https://storage.googleapis.com/download.tensorflow.org/"
        "example_images/flower_photos.tgz"
    )
    root = Path(
        tf.keras.utils.get_file(
            fname="flower_classification_data",
            origin=source,
            untar=True,
        )
    )

    train = tf.keras.utils.image_dataset_from_directory(
        root,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        root,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train.class_names
    autotune = tf.data.AUTOTUNE
    train = train.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    validation = validation.cache().prefetch(autotune)
    return train, validation, class_names


def build_custom_cnn(class_count):
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.Rescaling(1.0 / 255)(x)

    for filters in (32, 64, 128):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            activation="relu",
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return Model(inputs, outputs, name="Custom_CNN")


def build_efficientnet(class_count):
    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )
    backbone.trainable = False

    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return Model(inputs, outputs, name="EfficientNetB0_Transfer")


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def plot_comparison(custom_history, transfer_history):
    epochs = range(1, EPOCHS + 1)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    for key, title, axis in (
        ("val_accuracy", "Validation accuracy", axes[0]),
        ("val_loss", "Validation loss", axes[1]),
    ):
        axis.plot(
            epochs,
            custom_history.history[key],
            marker="o",
            label="Custom CNN",
        )
        axis.plot(
            epochs,
            transfer_history.history[key],
            marker="s",
            label="EfficientNetB0",
        )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.3)

    figure.tight_layout()
    plt.show()


def main():
    train_data, validation_data, class_names = load_flower_data()
    print("Classes:", ", ".join(class_names))

    custom_model = build_custom_cnn(len(class_names))
    compile_model(custom_model)
    custom_history = custom_model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
    )

    transfer_model = build_efficientnet(len(class_names))
    compile_model(transfer_model)
    transfer_history = transfer_model.fit(
        train_data,
        validation_data=validation_data,
        epochs=EPOCHS,
    )

    custom_loss, custom_accuracy = custom_model.evaluate(
        validation_data,
        verbose=0,
    )
    transfer_loss, transfer_accuracy = transfer_model.evaluate(
        validation_data,
        verbose=0,
    )

    print("\nModel evaluation")
    print(f"Custom CNN      | accuracy: {custom_accuracy:.4f} | loss: {custom_loss:.4f}")
    print(
        f"EfficientNetB0  | accuracy: {transfer_accuracy:.4f} "
        f"| loss: {transfer_loss:.4f}"
    )

    plot_comparison(custom_history, transfer_history)


if __name__ == "__main__":
    main()
