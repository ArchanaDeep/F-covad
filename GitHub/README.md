# F-CoVaD (Minimal Reference Implementation)

This repository provides a compact, single-script reference implementation
of the F-CoVaD pipeline described in the manuscript:

> Bridging Data Scarcity in COVID-19 Chest X-Ray Analysis:
> A GAN-Augmented Deep Learning and Transformer-Based Framework

The script `fcovad_pipeline.py` demonstrates:

- Loading a CSV of CXR image paths and labels (Normal / Pneumonia / COVID-19)
- Preprocessing and splitting into train/validation/test
- Training a simple DCGAN to generate synthetic COVID-19 images
- Augmenting the training set with GAN-generated images
- Training two classifiers (VGG16-based and ResNet50-based)
- Building a simple weighted ensemble
- Evaluating on an internal test split

This code is deliberately compact and easy to read, intended for
reproducibility and educational clarity rather than raw performance.
