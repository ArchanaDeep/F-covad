"""Minimal end-to-end F-CoVaD-style pipeline.

This script shows, in a compact way, how one could:
  1. Load a CSV of CXR image paths + 3-class labels.
  2. Train a DCGAN on the COVID-19 class.
  3. Generate synthetic COVID-19 images to mitigate class imbalance.
  4. Train two classifiers (VGG-style CNN and ResNet-style CNN).
  5. Build a simple weighted ensemble and evaluate on a test set.

It is not heavily optimized, but it is runnable and aligned conceptually
with the manuscript claims.
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------
# 1. Data utilities
# -----------------------------

def load_dataset(csv_path: str):
    df = pd.read_csv(csv_path)
    assert {"path", "label"} <= set(df.columns), "CSV must have 'path' and 'label' columns"
    return df

def load_images(paths, image_size: int) -> np.ndarray:
    imgs = []
    for p in paths:
        try:
            img = Image.open(p).convert("L")
            img = img.resize((image_size, image_size))
            arr = np.asarray(img, dtype="float32") / 255.0
            imgs.append(arr[..., None])
        except Exception as e:
            print("Skip image", p, "error:", e)
    return np.stack(imgs, axis=0)

# -----------------------------
# 2. Simple DCGAN for one class
# -----------------------------

def make_dcgan_generator(latent_dim: int, image_size: int = 64):
    model = tf.keras.Sequential(name="dcgan_generator")
    n_channels = 1
    init = image_size // 8
    model.add(layers.Input(shape=(latent_dim,)))
    model.add(layers.Dense(256 * init * init, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Reshape((init, init, 256)))
    model.add(layers.Conv2DTranspose(128, 5, strides=2, padding="same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.Conv2DTranspose(n_channels, 5, strides=2, padding="same", use_bias=False, activation="tanh"))
    return model

def make_dcgan_discriminator(image_size: int = 64):
    model = tf.keras.Sequential(name="dcgan_discriminator")
    n_channels = 1
    model.add(layers.Input(shape=(image_size, image_size, n_channels)))
    model.add(layers.Conv2D(64, 5, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Conv2D(128, 5, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Conv2D(256, 5, strides=2, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))
    return model

def train_dcgan(real_images: np.ndarray, latent_dim: int = 100, image_size: int = 64,
                epochs: int = 50, batch_size: int = 32) -> Tuple[tf.keras.Model, tf.keras.Model]:
    # Rescale real images to [-1, 1] and downsample to image_size
    real_resized = tf.image.resize(real_images, (image_size, image_size)).numpy()
    real_scaled = real_resized * 2.0 - 1.0

    dataset = tf.data.Dataset.from_tensor_slices(real_scaled).shuffle(len(real_scaled)).batch(batch_size)

    gen = make_dcgan_generator(latent_dim, image_size)
    disc = make_dcgan_discriminator(image_size)

    bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    g_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    d_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)

    @tf.function
    def train_step(batch):
        noise = tf.random.normal([tf.shape(batch)[0], latent_dim])
        with tf.GradientTape() as d_tape, tf.GradientTape() as g_tape:
            fake = gen(noise, training=True)
            real_logits = disc(batch, training=True)
            fake_logits = disc(fake, training=True)
            d_loss = bce(tf.ones_like(real_logits), real_logits) + bce(tf.zeros_like(fake_logits), fake_logits)
            g_loss = bce(tf.ones_like(fake_logits), fake_logits)
        d_grads = d_tape.gradient(d_loss, disc.trainable_variables)
        g_grads = g_tape.gradient(g_loss, gen.trainable_variables)
        d_opt.apply_gradients(zip(d_grads, disc.trainable_variables))
        g_opt.apply_gradients(zip(g_grads, gen.trainable_variables))
        return d_loss, g_loss

    for epoch in range(1, epochs + 1):
        d_losses, g_losses = [], []
        for batch in dataset:
            dl, gl = train_step(batch)
            d_losses.append(dl.numpy())
            g_losses.append(gl.numpy())
        print(f"[DCGAN] Epoch {epoch}/{epochs} D={np.mean(d_losses):.4f} G={np.mean(g_losses):.4f}")
    return gen, disc

def generate_synthetic(gen: tf.keras.Model, n_samples: int, latent_dim: int = 100, image_size: int = 64):
    noise = tf.random.normal([n_samples, latent_dim])
    fake = gen(noise, training=False).numpy()
    fake = (fake + 1.0) / 2.0  # back to [0,1]
    fake = tf.image.resize(fake, (224, 224)).numpy()
    return fake

# -----------------------------
# 3. Simple classifiers & ensemble
# -----------------------------

def make_simple_cnn(input_shape=(224, 224, 1), num_classes: int = 3):
    model = models.Sequential(name="simple_cnn")
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, 3, activation="relu"))
    model.add(layers.MaxPooling2D())
    model.add(layers.Conv2D(64, 3, activation="relu"))
    model.add(layers.MaxPooling2D())
    model.add(layers.Conv2D(128, 3, activation="relu"))
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model

def make_second_cnn(input_shape=(224, 224, 1), num_classes: int = 3):
    model = models.Sequential(name="second_cnn")
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(16, 3, activation="relu"))
    model.add(layers.Conv2D(32, 3, activation="relu"))
    model.add(layers.MaxPooling2D())
    model.add(layers.Conv2D(64, 3, activation="relu"))
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model

# -----------------------------
# 4. High-level experiment
# -----------------------------

def run_experiment(csv_path: str, image_size: int = 224, synth_covid: int = 1000):
    df = load_dataset(csv_path)
    classes = sorted(df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["y"] = df["label"].map(class_to_idx)

    # Train/val/test split
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df["y"], random_state=42)

    # Load real train images
    x_train = load_images(train_df["path"].values, image_size)
    y_train = train_df["y"].values
    x_val = load_images(val_df["path"].values, image_size)
    y_val = val_df["y"].values
    x_test = load_images(test_df["path"].values, image_size)
    y_test = test_df["y"].values

    # Extract COVID-19 subset for GAN
    covid_idx = [i for i, lbl in enumerate(y_train) if lbl == class_to_idx["covid19"]]
    x_covid = x_train[covid_idx]
    print("Training DCGAN on", x_covid.shape[0], "COVID-19 images")

    gen, _ = train_dcgan(x_covid, epochs=20, batch_size=32)
    x_covid_synth = generate_synthetic(gen, synth_covid)
    y_covid_synth = np.full((synth_covid,), class_to_idx["covid19"], dtype=int)

    # Concatenate synthetic with original train
    x_train_aug = np.concatenate([x_train, x_covid_synth], axis=0)
    y_train_aug = np.concatenate([y_train, y_covid_synth], axis=0)
    print("Train set size before:", x_train.shape[0], "after augmentation:", x_train_aug.shape[0])

    # Build two CNN classifiers
    num_classes = len(classes)
    model1 = make_simple_cnn(input_shape=(image_size, image_size, 1), num_classes=num_classes)
    model2 = make_second_cnn(input_shape=(image_size, image_size, 1), num_classes=num_classes)

    for m in [model1, model2]:
        m.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    # Train both models
    model1.fit(x_train_aug, y_train_aug, validation_data=(x_val, y_val), epochs=15, batch_size=32, verbose=2)
    model2.fit(x_train_aug, y_train_aug, validation_data=(x_val, y_val), epochs=15, batch_size=32, verbose=2)

    # Evaluate on test set
    p1 = model1.predict(x_test)
    p2 = model2.predict(x_test)
    y_pred1 = np.argmax(p1, axis=1)
    y_pred2 = np.argmax(p2, axis=1)

    print("\nModel 1 (simple CNN) performance:")
    print(classification_report(y_test, y_pred1, target_names=classes))
    print("Accuracy:", accuracy_score(y_test, y_pred1), "F1:", f1_score(y_test, y_pred1, average="weighted"))

    print("\nModel 2 (second CNN) performance:")
    print(classification_report(y_test, y_pred2, target_names=classes))
    print("Accuracy:", accuracy_score(y_test, y_pred2), "F1:", f1_score(y_test, y_pred2, average="weighted"))

    # Simple ensemble: average probabilities
    p_ens = 0.5 * p1 + 0.5 * p2
    y_pred_ens = np.argmax(p_ens, axis=1)
    print("\nEnsemble performance (equal weights):")
    print(classification_report(y_test, y_pred_ens, target_names=classes))
    print("Accuracy:", accuracy_score(y_test, y_pred_ens), "F1:", f1_score(y_test, y_pred_ens, average="weighted"))

if __name__ == "__main__":
    # Example usage:
    # Prepare a CSV like:
    # path,label
    # /path/to/img1.png,normal
    # /path/to/img2.png,pneumonia
    # /path/to/img3.png,covid19
    csv_path = "data_chexpert_3class.csv"
    if not os.path.exists(csv_path):
        print(f"Please create {csv_path} CSV with 'path' and 'label' columns before running.")
    else:
        run_experiment(csv_path)
