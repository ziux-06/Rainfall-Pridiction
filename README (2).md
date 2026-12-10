# Rainfall Prediction Using Machine Learning

## Project Overview

This project analyzes historical rainfall data in India and builds machine learning regression models to predict **annual rainfall** using monthly rainfall measurements and the division identifier.

The notebook uses the historical dataset `rainfall in india 1901-2015.csv` and covers data exploration, preprocessing, visualization, model training, and evaluation.

## Objectives

- Explore historical rainfall patterns across divisions and months.
- Inspect and handle missing values.
- Reduce the influence of outliers in monthly and annual rainfall columns.
- Examine relationships between rainfall variables.
- Train and compare regression models for annual rainfall prediction.

## Dataset

**Dataset file:** `rainfall in india 1901-2015.csv`

The notebook expects the CSV to contain columns for:

- `SUBDIVISION` / division information (the notebook uses `DIVISION`)
- Monthly rainfall: `JAN`, `FEB`, `MAR`, `APR`, `MAY`, `JUN`, `JUL`, `AUG`, `SEP`, `OCT`, `NOV`, `DEC`
- Annual rainfall: `ANNUAL`
- Seasonal rainfall columns: `Jan-Feb`, `Mar-May`, `Jun-Sep`, and `Oct-Dec` (these are removed during preprocessing)

The notebook reads the CSV from a Google Drive path. Update that path to match your own dataset location before running the notebook.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- ydata-profiling
- SciPy
- scikit-learn
- XGBoost
- Joblib
- Google Colab / Jupyter Notebook

## Workflow

### 1. Data loading and exploration

- Load the rainfall CSV into a Pandas DataFrame.
- Generate a profiling report using `ydata-profiling`.
- Inspect missing values, descriptive statistics, and DataFrame information.
- Use boxplots to examine rainfall distributions.

### 2. Data preprocessing

- Fill missing `JAN` values with `0.0`.
- Fill missing values in the other monthly columns and `ANNUAL` with their respective column medians.
- Apply winsorization with a 15% limit to the monthly and annual rainfall columns to reduce the influence of extreme values.
- Strip whitespace from column names.
- Remove the seasonal aggregate columns: `Jan-Feb`, `Mar-May`, `Jun-Sep`, and `Oct-Dec`.
- Encode the `DIVISION` column using `LabelEncoder`.

### 3. Exploratory data analysis

- Review division value counts.
- Plot a correlation heatmap to inspect relationships among the numerical features.

### 4. Feature selection and data splitting

- **Target (`y`):** `ANNUAL`
- **Features (`X`):** all remaining columns after preprocessing
- Split the data into training and testing sets using an 80:20 ratio and `random_state=42`.

### 5. Feature scaling

Apply `StandardScaler` to the training and test feature sets. The scaler is fitted on the training data and then used to transform the test data.

### 6. Model training and evaluation

The notebook experiments with these regression algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- Support Vector Regression (SVR)
- K-Nearest Neighbors Regressor
- XGBoost Regressor

The notebook evaluates models using the **R² score**. It also includes Mean Squared Error (MSE) and Root Mean Squared Error (RMSE) calculations in the Random Forest section, although that notebook cell currently has a `NameError` and needs to be rerun after the scaled training data has been created.

## Results

The following R² scores are present in the saved notebook outputs:

| Model | R² score |
|---|---:|
| Gradient Boosting Regressor | 0.97899 |
| K-Nearest Neighbors Regressor | 0.96727 |
| XGBoost Regressor | 0.96437 |
| Support Vector Regression | 0.40078 |
| Decision Tree Regressor | 0.90499 |
| Linear Regression | 0.96112 |

**Best recorded result:** Gradient Boosting Regressor, with an R² score of approximately **0.979**.

These scores are the outputs saved in the notebook and may vary if the data, preprocessing, library versions, or model settings change. The Random Forest result is not available in the saved output because its execution failed.

## Project Structure

A suggested repository structure:

```text
rainfall-prediction/
├── rainfall_pred.ipynb
├── rainfall in india 1901-2015.csv
├── best_gb.pkl              # generated model artifact, if saved correctly
└── README.md
```

If the dataset is not included in the repository, add instructions for obtaining it and place it at the path configured in the notebook.

## How to Run

1. Clone or download this repository.
2. Open `rainfall_pred.ipynb` in Google Colab or Jupyter Notebook.
3. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn ydata-profiling xgboost joblib
   ```

4. Make sure the rainfall CSV is available and update the `pd.read_csv(...)` path in the notebook.
5. Run the notebook cells in order.

## Important Notebook Notes

- The notebook imports `preprocess1`, but the visible workflow does not use its functions. If you keep that import, install the package or remove the import if it is unnecessary.
- The Random Forest cell in the saved notebook output failed with `NameError: X_train_scaled is not defined`. Rerun the scaling cell and then rerun the Random Forest cell to obtain its metrics.
- The final save cell currently assigns `best_model = GradientBoostingRegressor` (the estimator class) rather than the trained model instance. To save the fitted model, use:

  ```python
  best_model = gb
  joblib.dump(best_model, "best_gb.pkl")
  ```

  Ensure the `gb.fit(...)` cell has run successfully before saving.
- The notebook uses a Google Drive-specific input path and changes directory to a Google Drive folder. Update these paths when running locally.

## Future Improvements

- Use cross-validation and hyperparameter tuning to compare models more robustly.
- Report MAE, MSE, RMSE, and R² consistently for every model.
- Investigate whether `SUBDIVISION` or `DIVISION` is the intended geographic feature and encode it consistently.
- Check the effect of the chosen missing-value and winsorization strategies on model performance.
- Save the complete prediction pipeline, including preprocessing and scaling, so new data can be transformed consistently.
- Add residual plots and actual-versus-predicted visualizations.
- Validate performance on data separated by year or region to test generalization.

## Author

Add your name, GitHub profile, and contact details here.
