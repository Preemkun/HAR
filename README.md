# Human Activity Recognition Using Smartphones

A group data analytics project (Group E) that classifies six daily activities from smartphone sensor data and compares four techniques on predictive performance and computational cost.

**Team members:** Pithiwit Noiphichai, Kanyanat Kongsri, Wasinee Poungmak

## Objectives

- Classify walking, walking upstairs, walking downstairs, sitting, standing and laying
- Compare Logistic Regression, SVM, Random Forest and a 1D-CNN
- Study how key parameters affect performance
- Compare Accuracy, Macro-F1, training time, prediction time and model size

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

- 30 participants wearing a Samsung Galaxy S II on the waist
- Accelerometer and gyroscope sampled at 50 Hz
- Windows of 2.56 s (128 readings) with 50% overlap
- 10,299 windows: 7,352 for training (21 people) and 2,947 for testing (9 people)

The train and test sets share no participants.

## Methods

| Model | Input | Preprocessing | Parameters studied | Selected |
|---|---|---|---|---|
| Logistic Regression | 561 features | StandardScaler | C | C = 1 |
| SVM (RBF) | 561 features | StandardScaler | C, gamma | C = 10, gamma = 0.0001 |
| Random Forest | 561 features | none | n_estimators, max_depth | 100 trees, depth 5 |
| 1D-CNN | 128 x 9 raw signals | none added | kernel size, epochs | kernel 7, 4 epochs |

- Classical models: 3-fold GroupKFold by participant, selected by Macro-F1
- 1D-CNN: 16 participants for fitting and 5 for validation, with early stopping
- CNN layers: Conv1D(64), MaxPooling, Conv1D(128), GlobalAveragePooling, Dense(64), Dropout(0.3), Softmax(6)
- Baseline: majority-class `DummyClassifier`

## Results (test set)

| Model | Accuracy | Macro-F1 | Train (s) | Predict (ms / 1,000 windows) | Size (MB) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9555 | 0.9554 | 5.72 | 10.90 | 0.042 |
| SVM (RBF) | 0.9477 | 0.9473 | 1.56 | 934.56 | 8.590 |
| 1D-CNN | 0.9016 | 0.9017 | 6.37 | 214.77 | 0.880 |
| Random Forest | 0.8911 | 0.8866 | 9.51 | 6.80 | 0.608 |
| Baseline | 0.1822 | 0.0514 | 0.001 | 0.06 | 0.001 |

Timings come from a single Google Colab session (CNN on GPU, other models on CPU).

## Key findings

- **Logistic Regression** was chosen: highest Macro-F1, smallest model and fast prediction.
- **SVM** came close but was the slowest at prediction and the largest.
- **1D-CNN** was weakest on sitting (F1 0.786) and standing (0.814).
- **Random Forest** predicted fastest but had the lowest Macro-F1 of the four.

## Limitations

- Only 30 participants in a controlled setting, one phone model and one phone position
- One run and one train/test split, so small differences may not be reliable
- The final model was picked by comparing test scores, so its score may be slightly optimistic
- Classical prediction time excludes feature extraction
- The CNN and classical models use different inputs, so this is not an architecture-only comparison
- The best CNN kernel size is at the edge of the tested range

## Future work

- Repeat with several seeds and participant splits
- Test larger CNN kernels and tune filters and learning rate
- Reduce redundant features and include extraction time
- Test other phone positions and devices

## Project structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/HAR_DA_Project.ipynb
└── slides/
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/HAR_DA_Project.ipynb
```

The notebook downloads the dataset automatically, so an internet connection is needed on the first run. It can also be opened in Google Colab.

## Citation

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K (CC BY 4.0)
