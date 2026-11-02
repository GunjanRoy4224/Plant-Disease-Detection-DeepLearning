# 1. Project Title

**Crop Disease Detection Using Convolutional Neural Networks**

## 2. Brief Project Description

The objective of this project is to develop an image-classification system that identifies crop diseases from images of plant leaves using a Convolutional Neural Network (CNN).

The system will take a plant-leaf image as input and classify it into one of the disease or healthy categories represented in the dataset. The project will involve image preprocessing, CNN model development, training, and performance evaluation.

The model's performance will be evaluated using accuracy, precision, recall, F1-score, and a confusion matrix. The project aims to demonstrate how digital image processing and deep learning can be applied to automated crop-disease identification.

## 3. Method and Research Reference

**Selected method: Convolutional Neural Network (CNN)**

A CNN is a deep-learning model designed to learn visual patterns directly from images. It uses convolutional layers to extract features such as edges, textures, spots, and disease-related patterns from plant leaves. These features are passed through classification layers to predict the corresponding crop-disease category.

The CNN will be trained using labeled plant-leaf images. Its performance will be evaluated on separate test images that were not used during training.

**Mandatory research reference:**

Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection*. Frontiers in Plant Science, 7, 1419.

Research paper: https://doi.org/10.3389/fpls.2016.01419

This paper demonstrates deep-learning-based classification of plant diseases using the PlantVillage dataset and provides the primary research foundation for the proposed project.

## 4. Dataset Link

**Dataset name: PlantVillage Dataset**

Official GitHub repository: https://github.com/spMohanty/PlantVillage-Dataset

The PlantVillage dataset contains approximately 54,000 images of healthy and diseased plant leaves across multiple crop species and disease categories. It is suitable for supervised image classification and is the dataset used in the research paper referenced above.

The project will use the color images and their corresponding labels to train and evaluate the CNN model.

**Expected outcome:** A trained CNN model capable of classifying plant-leaf images into the dataset's disease categories, accompanied by quantitative evaluation results and example predictions.


## Current Progress
- [x] Git repository initialized
- [x] Dataset downloaded
- [x] Dataset structure inspected
- [x] Image representation matching investigated
- [ ] Image preprocessing
- [ ] Segmentation
- [ ] CNN implementation and training
- [ ] Experimental evaluation
- [ ] Final repor