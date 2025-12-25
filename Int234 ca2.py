# ============================================
# STEP 1: IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Evaluation metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ============================================
# STEP 2: LOAD DATASET
# ============================================

# Load your cybersecurity dataset
data = pd.read_csv(r"C:\Users\91707\Downloads\Global_Cybersecurity_Threats_2015-2024-_1_ (1).csv")

# Clean column names (remove extra spaces)
data.columns = data.columns.str.strip().str.replace('  ', ' ')

# Define target variable
target = "Financial Loss in Million Doller"

# Drop rows where target is missing
data = data.dropna(subset=[target])

# Drop column with mostly missing values or non-predictive IDs
data = data.drop(columns=["Attack_ID"])

print(data.head())
print(data.info())
print(data.isnull().sum())


# ============================================
# STEP 3: DEFINE TARGET & FEATURES
# ============================================

X = data.drop(columns=[target])
y = data[target]

# Identify column types from X only
numeric_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include="object").columns


# ============================================
# STEP 4: PREPROCESSING PIPELINES
# ============================================

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ]
)


# ============================================
# STEP 5: TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ============================================
# STEP 6: EVALUATION FUNCTION
# ============================================

def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print("MAE :", mae)
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R2  :", r2)

    return mae, mse, rmse, r2


# ============================================
# STEP 7: LINEAR REGRESSION
# ============================================

linear_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)
pred_lr = linear_model.predict(X_test)

mae1, mse1, rmse1, r21 = evaluate_model(
    "LINEAR REGRESSION", y_test, pred_lr
)


# ============================================
# STEP 8: POLYNOMIAL REGRESSION (SAFE VERSION)
# ============================================

print("\n================ POLYNOMIAL REGRESSION ================")

poly_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("poly", PolynomialFeatures(degree=1, include_bias=False)),
    ("model", LinearRegression())
])

poly_model.fit(X_train, y_train)
pred_poly = poly_model.predict(X_test)

mae2, mse2, rmse2, r22 = evaluate_model(
    "POLYNOMIAL REGRESSION (DEGREE = 1)", y_test, pred_poly
)


# ============================================
# STEP 9: RANDOM FOREST REGRESSION (SAFE VERSION)
# ============================================

print("\n================ RANDOM FOREST REGRESSION ================")

rf_model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ))
])

rf_model.fit(X_train, y_train)
pred_rf = rf_model.predict(X_test)

mae3, mse3, rmse3, r23 = evaluate_model(
    "RANDOM FOREST REGRESSION", y_test, pred_rf
)


# ============================================
# STEP 10: FINAL MODEL COMPARISON (PRINT ONLY)
# ============================================

print("\n================ FINAL MODEL COMPARISON ================\n")

print("{:<22} {:<10} {:<10} {:<10} {:<10}".format(
    "MODEL", "MAE", "MSE", "RMSE", "R2"
))
print("-" * 65)

print("{:<22} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f}".format(
    "Linear Regression", mae1, mse1, rmse1, r21
))

print("{:<22} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f}".format(
    "Polynomial Regression", mae2, mse2, rmse2, r22
))

print("{:<22} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f}".format(
    "Random Forest", mae3, mse3, rmse3, r23
))

print("\n================ END =================\n")


# ============================================
# STEP 11: CORRELATION HEATMAP
# ============================================

plt.figure(figsize=(10, 8))
sns.heatmap(
    data[numeric_cols.tolist() + [target]].corr(),
    annot=True,
    cmap="Spectral",
    linewidths=0.5
)
plt.title("Correlation Heatmap - Cybersecurity Indicators", fontsize=16)
plt.show()


# ============================================
# STEP 12: SCATTER PLOT
# ============================================

plt.figure(figsize=(8, 5))
plt.scatter(data["Number of Affected Users"], data[target], alpha=0.6, color='blue')
plt.xlabel("Number of Affected Users")
plt.ylabel("Financial Loss (Millions)")
plt.title("Scatter Plot: Affected Users vs Financial Loss")
plt.grid(True)
plt.show()


# ============================================
# STEP 13: HISTOGRAMS
# ============================================

data[numeric_cols].hist(
    figsize=(12, 8),
    color="skyblue",
    edgecolor="black"
)
plt.suptitle("Distribution of Numeric Cybersecurity Features", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()


# ============================================
# STEP 14: VIOLIN PLOT
# ============================================

plt.figure(figsize=(12, 6))
sns.violinplot(
    x='Target Industry', 
    y=target, 
    data=data, 
    palette="muted"
)
plt.title("Distribution of Financial Loss by Target Industry (Violin Plot)", fontsize=16)
plt.xticks(rotation=45)
plt.show()


# ============================================
# STEP 15: BOXPLOT
# ============================================

plt.figure(figsize=(10, 6))
sns.boxplot(data=data[numeric_cols], palette="Set3")
plt.title("Boxplot of Numerical Indicators", fontsize=16)
plt.show()


# ============================================
# STEP 16: COUNT PLOT
# ============================================

plt.figure(figsize=(12, 6))
sns.countplot(
    x='Target Industry', 
    data=data, 
    palette='viridis', 
    order=data['Target Industry'].value_counts().index
)
plt.title("Attack Frequency by Target Industry (Count Plot)", fontsize=16)
plt.xticks(rotation=45)
plt.show()
