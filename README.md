# EDA on Diabetes Dataset

Exploratory data analysis and a K-Nearest Neighbors (KNN) classifier built on the **Pima Indians Diabetes Database**. The notebook walks through data inspection, visualization, feature scaling, model training, and evaluation to predict whether a patient has diabetes.

## Dataset

- **Source:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (Kaggle)
- **File expected:** `../input/pima-indians-diabetes-database/diabetes.csv`
- **Target variable:** `Outcome` (0 = no diabetes, 1 = diabetes)
- **Features:**
  - `Pregnancies`
  - `Glucose`
  - `BloodPressure`
  - `SkinThickness`
  - `Insulin`
  - `BMI`
  - `DiabetesPedigreeFunction`
  - `Age`

## Project Structure

The notebook is organized into the following sections:

1. **Imports** – pandas, numpy, matplotlib, seaborn
2. **Data Loading** – read the CSV into a DataFrame
3. **Initial Inspection**
   - `head()`, `describe()`, `info()`
   - Missing value check
   - Duplicate check
4. **Data Visualization**
   - Countplot of the target class (`Outcome`)
   - Boxplots for all features (outlier detection)
   - Pairplot colored by `Outcome`
   - Histograms with KDE for all features
   - Correlation heatmap
5. **Preprocessing**
   - Feature scaling with `StandardScaler`
   - Train/test split (70/30)
6. **Modeling – K-Nearest Neighbors**
   - Trains KNN for `k = 1` to `14`
   - Tracks train and test accuracy for each `k`
   - Plots accuracy vs. `k` to identify the best value
7. **Evaluation**
   - Final model trained with best `k`
   - Confusion matrix
   - Classification report (precision, recall, F1-score)

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

1. Download the dataset from Kaggle and place `diabetes.csv` in `../input/pima-indians-diabetes-database/` relative to the notebook (or update the file path in the second cell).
2. Open `eda-on-diabetes-dataset-1.ipynb` in Jupyter Notebook, JupyterLab, or Kaggle/Colab.
3. Run all cells sequentially.

## Results

- The optimal number of neighbors (`k`) is selected based on the highest test accuracy from the accuracy-vs-k plot.
- Model performance is summarized via a confusion matrix and classification report, showing precision, recall, and F1-score for both classes.

## Notes

- No missing values are present in the raw data (though some biologically implausible zero values, e.g. in `Glucose`, `BloodPressure`, `Insulin`, are common in this dataset and worth treating as missing in further work).
- Features are standardized before KNN since it is a distance-based algorithm sensitive to feature scale.

## License

Dataset license follows the original Kaggle source terms. Notebook content provided for educational/portfolio purposes.
