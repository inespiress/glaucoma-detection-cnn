# Glaucoma detection from retinal fundus images (CNN in R)

A convolutional neural network that classifies retinal fundus images as **glaucoma** or **normal**, built in R with Keras and TensorFlow. Course project for the MSc in Biomedical Engineering at ISEP (2024/25).

## How it works

- **Data split** (`R/split_data.R`): splits each dataset into train, validation and test sets (80/10/10), keeping both classes in every set, with a fixed seed for reproducibility.
- **Model** (`R/train_cnn.R`): two convolutional layers (32 filters, 3×3) with max pooling, followed by two dense layers (256 and 128 units) with L2 regularisation, batch normalisation and dropout, and a softmax output.
- **Training**: Adam optimiser (learning rate 0.0005), data augmentation (rotation, shifts, zoom, shear, flips, brightness), early stopping and learning-rate reduction on plateau.
- **Evaluation**: test-set loss and accuracy, confusion matrix, training curves, and visualisation of the learned filters and feature maps.

The model was evaluated on five public datasets (ACRIMA, Drishti-GS, HRF, ORIGA-light and RIM-ONE) and compared with a published DCGAN + DenseNet-121 approach.

## Running it

1. Install R with the `keras`, `tensorflow`, `ggplot2`, `pheatmap` and `magick` packages.
2. Download the datasets from their original sources and place them under `data/raw/<dataset>/Glaucoma` and `data/raw/<dataset>/Normal`. The images are not included in this repository.
3. Run `R/split_data.R`, choosing the dataset in the last lines, then run `R/train_cnn.R` pointing to the split you created.

## Tech

R · Keras · TensorFlow · ggplot2 · pheatmap

## Authors

Inês Pires and Beatriz Mateus
