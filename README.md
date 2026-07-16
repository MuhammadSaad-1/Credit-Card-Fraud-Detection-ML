# Credit-Card-Fraud-Detection-ML
This project is based on using a single dataset to train a single or multiple ML models to detect Credit card fraudulent transactions.

Dataset Link: https://www.kaggle.com/datasets/kartik2112/fraud-detection
Kaggle; Credit Card Transactions Fraud Detection Dataset by Kartik Shenoy

## Project Structure

The root directory contains the following important folders and files:

* **`Code/`**: Contains the Jupyter Notebook (`Main_code_file.ipynb`) where all the data processing, exploratory data analysis, feature engineering, and data balancing steps are executed.
* **Reports**: The root directory also contains a Word documents folder and a PDF folder containing the project progress step by step.

## Prerequisites

To run the notebook, you will need Python 3 installed along with the following libraries:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `imbalanced-learn`

You can install these dependencies via your terminal:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

## How to Run the Notebook

1. **Download Dataset**: Download the Kaggle "Credit Card Transactions Fraud Detection Dataset" and place it in a local `Dataset` folder (e.g. `Dataset/fraudTrain.csv/fraudTrain.csv` relative to the project root).
2. **Open Terminal**: Open your terminal or command prompt.
3. **Navigate to the Code Directory**:
   ```bash
   cd Code
   ```
4. **Launch Jupyter**: Start your Jupyter Notebook environment:
   ```bash
   jupyter notebook
   ```
   *(Alternatively, you can open the folder directly in an editor like VS Code that supports `.ipynb` files).*
5. **Execute**: Open `Main_code_file.ipynb` and run the cells sequentially (using `Shift + Enter` or by clicking "Run All"). This will execute the data understanding, preprocessing, scaling, and SMOTE balancing steps.
