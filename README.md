# 🌬️ ReneWind - Predictive Maintenance for Wind Turbines

This project implements a **deep neural network** to predict generator failures in wind turbines using transformed sensor data, enabling **predictive maintenance** and reducing operational costs.

Trained on 40 anonymized features, the model prioritizes **high Recall** to ensure real failures are rarely missed — critical for avoiding expensive replacements.

## 🔍 Key Features
- Binary classification (Failure `1` / No Failure `0`)
- Class imbalance handling via `class_weight`
- Regularization with Dropout
- Model evaluation focused on **Recall** and F1-score
- Built with: `TensorFlow`, `Keras`, `scikit-learn`, `pandas`, `seaborn`

## 📊 Objective
Minimize **False Negatives** (missed failures) even at the cost of higher False Positives (inspections), because:
> **Inspection Cost < Repair Cost < Replacement Cost**

## 🧪 Data
- `Train.csv`: 20,000 samples
- `Test.csv`: 5,000 samples
- 40 predictor variables (ciphered sensor data)
- 1 target variable (`Target`: 0 or 1)

> 🔐 *Note: Original sensor data is ciphered/transformed for confidentiality.*

## 🚀 Models Compared
| Model | Layers | Optimizer | Regularization | Class Weights |
|-------|--------|-----------|----------------|---------------|
| Model 0 | 1 | SGD | No | No |
| Model 1 | 2 | SGD | No | No |
| Model 2 | 3 | SGD | Dropout | No |
| **Model 3** | 3 | SGD | Dropout | ✅ Yes |
| Model 4 | 2 | Adam | No | No |
| Model 5 | 4 | Adam | Dropout | No |
| Model 6 | 4 | SGD | Dropout | ✅ Yes |

🎯 **Best Model: Model 3** (High Recall on validation & test sets)

## 📁 How to Use
1. Place `Train.csv` and `Test.csv` in the root directory
2. Run the notebook: `INN_ReneWind_Main_Project_LowCode_Notebook.ipynb`
3. Or train via script (after conversion)

## 🙌 Acknowledgments
Dataset provided by ReneWind for analytical use.