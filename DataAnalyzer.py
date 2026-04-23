# ==============================================================
#  Course 602 - Data Analytics using Python
#  Superstore Sales Dataset - Menu Driven Program
#  Tasks : 1-7, 9-13 (Supervised) + 14, 15, 16 (Unsupervised)
# ==============================================================

# ---- Import all required libraries ----
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ---- Supervised Learning imports ----
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report, silhouette_score
)

# ---- Unsupervised Learning imports ----
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

# ---- Global Variable : stores the loaded dataset ----
df = None


# ==============================================================
#  HELPER FUNCTIONS
# ==============================================================

def check_data():
    """Check if dataset is loaded before running any task."""
    if df is None:
        print("\n  [!] Please load the dataset first (Option 1).\n")
        return False
    return True


def save_and_show(filename):
    """Save plot to current folder and display it."""
    plt.savefig(f'./{filename}', bbox_inches='tight', dpi=150)
    plt.show()
    print(f"  [Saved] {filename}")


def get_num_cols(preferred=None):
    """Return preferred columns if they exist, else all numeric columns."""
    if preferred:
        return [c for c in preferred if c in df.columns]
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_clean_scaled_data(cols):
    """
    Returns a clean scaled numpy array for unsupervised models.
    - Drops rows with missing values
    - Scales using StandardScaler (mean=0, std=1)
    - Also returns the cleaned dataframe rows (for labeling later)
    """
    subset = df[cols].dropna().copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(subset)
    return X_scaled, subset


# ==============================================================
#  TASK 1 : Data Understanding
# ==============================================================
def task1():
    global df
    print("\n========== TASK 1 : Data Understanding ==========")

    path = input("  Enter CSV file path (e.g. superstore.csv) : ").strip()

    try:
        df = pd.read_csv(path, encoding='latin-1')
    except FileNotFoundError:
        print(f"\n  [!] File not found : {path}\n")
        df = None
        return

    print(f"\n  Dataset loaded! Shape : {df.shape[0]} rows x {df.shape[1]} columns")

    print("\n  --- First 5 Rows ---")
    print(df.head().to_string())

    print("\n  --- Last 5 Rows ---")
    print(df.tail().to_string())

    print("\n  --- Column Names ---")
    for i, col in enumerate(df.columns, 1):
        print(f"    {i}. {col}")

    print("\n  --- Data Types ---")
    print(df.dtypes.to_string())

    # Quantitative = numeric columns (Sales, Profit etc.)
    print("\n  --- Quantitative Columns (Numeric) ---")
    for c in df.select_dtypes(include=[np.number]).columns:
        print(f"    {c}")

    # Qualitative = text/category columns (Region, Category etc.)
    print("\n  --- Qualitative Columns (Text/Category) ---")
    for c in df.select_dtypes(exclude=[np.number]).columns:
        print(f"    {c}")

    print("\n  --- Basic Stats ---")
    print(df.describe().to_string())


# ==============================================================
#  TASK 2 : EDA - Univariate, Bivariate, Multivariate
# ==============================================================
def task2():
    if not check_data(): return
    print("\n========== TASK 2 : Exploratory Data Analysis ==========")
    print("  2a. Univariate Analysis  (1 variable)")
    print("  2b. Bivariate Analysis   (2 variables)")
    print("  2c. Multivariate Analysis (3+ variables)")
    choice = input("  Your choice (2a / 2b / 2c) : ").strip().lower()

    cols = get_num_cols(['Sales', 'Profit', 'Quantity', 'Discount'])

    # ---- Univariate : one column at a time ----
    if choice == '2a':
        target_cols = get_num_cols(['Sales', 'Profit', 'Quantity'])
        fig, axes = plt.subplots(len(target_cols), 2, figsize=(12, 4 * len(target_cols)))

        for i, col in enumerate(target_cols):
            # Histogram shows how values are distributed
            axes[i, 0].hist(df[col].dropna(), bins=30, color='steelblue', edgecolor='white')
            axes[i, 0].set_title(f'Histogram : {col}')
            axes[i, 0].set_xlabel(col)
            axes[i, 0].set_ylabel('Frequency')

            # Boxplot shows spread, median, and outliers
            axes[i, 1].boxplot(df[col].dropna(), patch_artist=True,
                               boxprops=dict(facecolor='lightblue'))
            axes[i, 1].set_title(f'Boxplot : {col}')
            axes[i, 1].set_ylabel(col)

        plt.suptitle('Univariate Analysis', fontsize=15, fontweight='bold')
        plt.tight_layout()
        save_and_show('task2a_univariate.png')

    # ---- Bivariate : compare two columns ----
    elif choice == '2b':
        pairs = [('Sales', 'Profit'), ('Discount', 'Profit'), ('Quantity', 'Sales')]
        pairs = [(a, b) for a, b in pairs if a in df.columns and b in df.columns]

        fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5))
        if len(pairs) == 1:
            axes = [axes]

        for ax, (x_col, y_col) in zip(axes, pairs):
            ax.scatter(df[x_col], df[y_col], alpha=0.4, color='coral', edgecolors='k', s=15)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f'{x_col} vs {y_col}')

        plt.suptitle('Bivariate Analysis - Scatter Plots', fontsize=15, fontweight='bold')
        plt.tight_layout()
        save_and_show('task2b_scatter.png')

        # Correlation matrix : shows strength of relationship (-1 to +1)
        print("\n  Correlation Matrix :")
        corr = df[cols].corr()
        print(corr.to_string())

        plt.figure(figsize=(7, 5))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    linewidths=0.5, square=True)
        plt.title('Correlation Heatmap', fontsize=13, fontweight='bold')
        plt.tight_layout()
        save_and_show('task2b_correlation.png')

    # ---- Multivariate : all variables together ----
    elif choice == '2c':
        hue = 'Category' if 'Category' in df.columns else None
        plot_df = df[cols + ([hue] if hue else [])].dropna()
        sns.pairplot(plot_df, hue=hue, plot_kws={'alpha': 0.4}, diag_kind='kde')
        plt.suptitle('Multivariate Pair Plot', y=1.01, fontsize=13, fontweight='bold')
        save_and_show('task2c_pairplot.png')

        plt.figure(figsize=(7, 5))
        sns.heatmap(df[cols].corr(), annot=True, cmap='YlGnBu', fmt='.2f', linewidths=0.5)
        plt.title('Multivariate Heatmap', fontsize=13, fontweight='bold')
        plt.tight_layout()
        save_and_show('task2c_heatmap.png')
    else:
        print("  Invalid choice.")


# ==============================================================
#  TASK 3 : Handling Missing Values and Outliers
# ==============================================================
def task3():
    if not check_data(): return
    print("\n========== TASK 3 : Missing Values & Outliers ==========")

    missing = df.isnull().sum()
    total_missing = missing.sum()

    if total_missing == 0:
        print("\n  No missing values found in the dataset!")
    else:
        print(f"\n  Found {total_missing} missing values :")
        print(missing[missing > 0].to_string())

        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in [np.float64, np.int64]:
                    fill_val = df[col].median()
                    df[col].fillna(fill_val, inplace=True)
                    print(f"  Filled '{col}' with Median = {fill_val:.2f}")
                else:
                    fill_val = df[col].mode()[0]
                    df[col].fillna(fill_val, inplace=True)
                    print(f"  Filled '{col}' with Mode = {fill_val}")

        print(f"\n  Missing values after fix : {df.isnull().sum().sum()}")

    # Detect outliers using Boxplot
    print("\n  Outlier Detection : Boxplots for numeric columns")
    num_cols = get_num_cols(['Sales', 'Profit', 'Quantity', 'Discount'])

    fig, axes = plt.subplots(1, len(num_cols), figsize=(4 * len(num_cols), 5))
    if len(num_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, num_cols):
        data = df[col].dropna()
        ax.boxplot(data, patch_artist=True, boxprops=dict(facecolor='lightyellow'))
        ax.set_title(f'{col}')
        ax.set_ylabel('Value')
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = ((data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)).sum()
        ax.set_xlabel(f'Outliers : {outliers}')

    plt.suptitle('Outlier Detection using Boxplots (IQR Method)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_and_show('task3_outliers.png')

    print("\n  Outlier Impact :")
    print("  - Outliers pull the Mean away from the center")
    print("  - They reduce model accuracy in regression")
    print("  - Detected using IQR : below Q1-1.5*IQR or above Q3+1.5*IQR")


# ==============================================================
#  TASK 4 : Spread of Data (Distribution Analysis)
# ==============================================================
def task4():
    if not check_data(): return
    print("\n========== TASK 4 : Spread of Data ==========")

    num_cols = get_num_cols(['Sales', 'Profit', 'Quantity', 'Discount'])

    for col in num_cols:
        data = df[col].dropna()
        skew = data.skew()
        print(f"\n  Column : {col}")
        print(f"    Mean            : {data.mean():.4f}")
        print(f"    Median          : {data.median():.4f}")
        print(f"    Std Deviation   : {data.std():.4f}")
        print(f"    Skewness        : {skew:.4f}")
        print(f"    Kurtosis        : {data.kurt():.4f}")

        if abs(skew) < 0.5:
            print(f"    Distribution    : Normal (symmetric)")
        elif skew > 0:
            print(f"    Distribution    : Right Skewed (tail goes right)")
        else:
            print(f"    Distribution    : Left Skewed (tail goes left)")

    fig, axes = plt.subplots(2, len(num_cols), figsize=(5 * len(num_cols), 8))

    for i, col in enumerate(num_cols):
        data = df[col].dropna()
        sns.histplot(data, kde=True, ax=axes[0, i], color='mediumpurple')
        axes[0, i].set_title(f'{col}\nSkew={data.skew():.2f}')
        axes[0, i].set_xlabel(col)
        axes[1, i].boxplot(data, patch_artist=True, boxprops=dict(facecolor='plum'))
        axes[1, i].set_title(f'Boxplot : {col}')

    plt.suptitle('Data Distribution & Spread', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_and_show('task4_spread.png')


# ==============================================================
#  TASK 5 : Automated EDA
# ==============================================================
def task5():
    if not check_data(): return
    print("\n========== TASK 5 : Automated EDA ==========")

    print("\n  1. df.describe() — Summary Statistics :")
    print(df.describe().to_string())

    print("\n  2. df.info() — Column Info :")
    df.info()

    print("\n  3. df.isnull().sum() — Missing Values :")
    print(df.isnull().sum().to_string())

    print("\n  4. df.corr() — Correlation :")
    print(df.select_dtypes(include=[np.number]).corr().to_string())

    def quick_eda(data, name="Dataset"):
        """Reusable EDA function — call on any dataframe."""
        print(f"\n  --- Quick EDA : {name} ---")
        print(f"  Shape      : {data.shape[0]} rows, {data.shape[1]} columns")
        print(f"  Missing    : {data.isnull().sum().sum()} values")
        print(f"  Duplicates : {data.duplicated().sum()} rows")
        num = data.select_dtypes(include=[np.number])
        if not num.empty:
            print(f"  Numeric Columns : {list(num.columns)}")
            for c in num.columns:
                print(f"    {c} → min={num[c].min():.2f}, max={num[c].max():.2f}, mean={num[c].mean():.2f}")

    quick_eda(df, "Superstore Sales")


# ==============================================================
#  TASK 6 : Regression Analysis (Covariance & Correlation)
# ==============================================================
def task6():
    if not check_data(): return
    print("\n========== TASK 6 : Regression Analysis ==========")

    required = ['Sales', 'Quantity', 'Discount']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    y = df['Sales']
    X_simple = df[['Quantity']]

    print("\n  Covariance Matrix (Sales, Quantity, Discount) :")
    print(df[['Sales', 'Quantity', 'Discount']].cov().to_string())

    print("\n  Correlation Matrix (Sales, Quantity, Discount) :")
    print(df[['Sales', 'Quantity', 'Discount']].corr().to_string())

    model = LinearRegression()
    model.fit(X_simple, y)

    print(f"\n  Simple Linear Regression : Sales = f(Quantity)")
    print(f"  Slope (coefficient) : {model.coef_[0]:.4f}")
    print(f"  Intercept           : {model.intercept_:.4f}")
    print(f"  Formula             : Sales = {model.coef_[0]:.2f} x Quantity + {model.intercept_:.2f}")

    sorted_df = df[['Quantity', 'Sales']].sort_values('Quantity')
    y_line = model.predict(sorted_df[['Quantity']])

    plt.figure(figsize=(8, 5))
    plt.scatter(df['Quantity'], df['Sales'], alpha=0.4, color='dodgerblue',
                label='Actual Data', s=20)
    plt.plot(sorted_df['Quantity'], y_line, color='red', linewidth=2,
             label='Regression Line')
    plt.xlabel('Quantity')
    plt.ylabel('Sales')
    plt.title('Simple Linear Regression : Sales vs Quantity', fontweight='bold')
    plt.legend()
    plt.tight_layout()
    save_and_show('task6_regression.png')


# ==============================================================
#  TASK 7 : Supervised Learning - SLR, MLR, Logistic Regression
# ==============================================================
def task7():
    if not check_data(): return
    print("\n========== TASK 7 : Supervised Learning - Regression Models ==========")

    required = ['Sales', 'Quantity', 'Discount', 'Profit']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    y = df['Sales']
    X_all = df[['Quantity', 'Discount', 'Profit']]

    scaler = StandardScaler()

    # Split : 70% train, 15% validation, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(X_all, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

    print(f"\n  Train : {len(X_train)} | Validation : {len(X_val)} | Test : {len(X_test)}")

    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # ---- (i) Simple Linear Regression : 1 feature ----
    print("\n  (i) Simple Linear Regression : Sales ~ Quantity")
    slr = LinearRegression()
    slr.fit(X_train_s[:, [0]], y_train)
    y_val_slr  = slr.predict(X_val_s[:, [0]])
    y_test_slr = slr.predict(X_test_s[:, [0]])
    print(f"  Validation → MAE: {mean_absolute_error(y_val, y_val_slr):.2f}  R2: {r2_score(y_val, y_val_slr):.4f}")
    print(f"  Test       → MAE: {mean_absolute_error(y_test, y_test_slr):.2f}  R2: {r2_score(y_test, y_test_slr):.4f}")

    # ---- (ii) Multiple Linear Regression : all features ----
    print("\n  (ii) Multiple Linear Regression : Sales ~ Quantity + Discount + Profit")
    mlr = LinearRegression()
    mlr.fit(X_train_s, y_train)
    y_val_mlr  = mlr.predict(X_val_s)
    y_test_mlr = mlr.predict(X_test_s)
    print(f"  Validation → MAE: {mean_absolute_error(y_val, y_val_mlr):.2f}  R2: {r2_score(y_val, y_val_mlr):.4f}")
    print(f"  Test       → MAE: {mean_absolute_error(y_test, y_test_mlr):.2f}  R2: {r2_score(y_test, y_test_mlr):.4f}")
    print(f"  Coefficients : {dict(zip(X_all.columns, mlr.coef_))}")

    # ---- (iii) Logistic Regression : classify Profitable / Not ----
    print("\n  (iii) Logistic Regression : Predict Profitable (1) or Not (0)")
    df['Profitable'] = (df['Profit'] > 0).astype(int)
    X_log = scaler.fit_transform(df[['Sales', 'Quantity', 'Discount']])
    y_log = df['Profitable']
    Xl_train, Xl_test, yl_train, yl_test = train_test_split(
        X_log, y_log, test_size=0.2, random_state=42, stratify=y_log
    )
    log_model = LogisticRegression(max_iter=1000, C=1.0)
    log_model.fit(Xl_train, yl_train)
    yl_pred = log_model.predict(Xl_test)
    acc = accuracy_score(yl_test, yl_pred)
    print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")

    cm = confusion_matrix(yl_test, yl_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Not Profitable', 'Profitable']).plot(cmap='Blues')
    plt.title('Logistic Regression - Confusion Matrix', fontweight='bold')
    plt.tight_layout()
    save_and_show('task7_logistic_cm.png')

    train_r2 = r2_score(y_train, mlr.predict(X_train_s))
    test_r2  = r2_score(y_test, y_test_mlr)
    print(f"\n  Overfitting Check → Train R2: {train_r2:.4f} | Test R2: {test_r2:.4f}")
    if train_r2 - test_r2 > 0.1:
        print("  → WARNING : Overfitting detected!")
    else:
        print("  → Good : Model generalizes well")


# ==============================================================
#  TASK 9 : Overfitting and Underfitting Analysis
# ==============================================================
def task9():
    if not check_data(): return
    print("\n========== TASK 9 : Overfitting & Underfitting Analysis ==========")

    required = ['Sales', 'Quantity', 'Discount', 'Profit']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    X = df[['Quantity', 'Discount', 'Profit']]
    y = df['Sales']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    train_sizes = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    train_r2_list, test_r2_list = [], []

    for size in train_sizes:
        X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, train_size=size, random_state=42)
        m = LinearRegression()
        m.fit(X_tr, y_tr)
        train_r2_list.append(r2_score(y_tr, m.predict(X_tr)))
        test_r2_list.append(r2_score(y_te, m.predict(X_te)))

    plt.figure(figsize=(9, 5))
    plt.plot([s * 100 for s in train_sizes], train_r2_list,
             marker='o', label='Train R2', color='royalblue', linewidth=2)
    plt.plot([s * 100 for s in train_sizes], test_r2_list,
             marker='s', label='Test R2', color='darkorange', linewidth=2)
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('Training Data Size (%)')
    plt.ylabel('R2 Score')
    plt.title('Overfitting vs Underfitting Analysis', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_and_show('task9_overfit_analysis.png')

    print("\n  How to read the graph :")
    print("  - Left side (small training) → Underfitting (both R2 are low)")
    print("  - Train R2 >> Test R2        → Overfitting")
    print("  - Train R2 close to Test R2  → Good model")


# ==============================================================
#  TASK 10 : Classification Task
# ==============================================================
def task10():
    if not check_data(): return
    print("\n========== TASK 10 : Classification Task ==========")

    required = ['Sales', 'Quantity', 'Discount', 'Profit']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    df['Profitable'] = (df['Profit'] > 0).astype(int)
    print(f"\n  Profitable (1)     : {df['Profitable'].sum()} rows")
    print(f"  Not Profitable (0) : {(df['Profitable'] == 0).sum()} rows")

    X = df[['Sales', 'Quantity', 'Discount']]
    y = df['Profitable']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print("\n  Classification Report :")
    print(classification_report(y_test, y_pred, target_names=['Not Profitable', 'Profitable']))

    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")

    ConfusionMatrixDisplay(cm, display_labels=['Not Profitable', 'Profitable']).plot(cmap='Greens')
    plt.title('Classification - Confusion Matrix', fontweight='bold')
    plt.tight_layout()
    save_and_show('task10_classification.png')


# ==============================================================
#  TASK 11 : Model Evaluation - Regression
# ==============================================================
def task11():
    if not check_data(): return
    print("\n========== TASK 11 : Model Evaluation - Regression ==========")

    required = ['Sales', 'Quantity', 'Discount', 'Profit']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    X = df[['Quantity', 'Discount', 'Profit']]
    y = df['Sales']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print("\n  Multiple Linear Regression - Evaluation :")
    print(f"  MSE  : {mse:.2f}   (lower is better)")
    print(f"  RMSE : {rmse:.2f}  (same unit as Sales)")
    print(f"  MAE  : {mae:.2f}   (average error per prediction)")
    print(f"  R2   : {r2:.4f}   (1.0 = perfect)")

    if r2 >= 0.75:
        print("\n  Result : GOOD model (R2 >= 0.75)")
    elif r2 >= 0.5:
        print("\n  Result : MODERATE model")
    else:
        print("\n  Result : POOR model — try more features")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.4, color='teal', s=20)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                 'r--', linewidth=2, label='Perfect Fit')
    axes[0].set_xlabel('Actual Sales')
    axes[0].set_ylabel('Predicted Sales')
    axes[0].set_title('Actual vs Predicted Sales')
    axes[0].legend()

    # Residual plot
    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.4, color='salmon', s=20)
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
    axes[1].set_xlabel('Predicted Sales')
    axes[1].set_ylabel('Residuals (Actual - Predicted)')
    axes[1].set_title('Residual Plot')

    plt.suptitle('Task 11 : Regression Evaluation', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save_and_show('task11_regression_eval.png')


# ==============================================================
#  TASK 12 : Model Evaluation - Classification
# ==============================================================
def task12():
    if not check_data(): return
    print("\n========== TASK 12 : Model Evaluation - Classification ==========")

    required = ['Sales', 'Quantity', 'Discount', 'Profit']
    if not all(c in df.columns for c in required):
        print(f"  [!] Need columns: {required}")
        return

    df['Profitable'] = (df['Profit'] > 0).astype(int)
    X = df[['Sales', 'Quantity', 'Discount']]
    y = df['Profitable']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)

    print(f"\n  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print("\n  Detailed Classification Report :")
    print(classification_report(y_test, y_pred, target_names=['Not Profitable', 'Profitable']))

    print("\n  Comparison : Regression vs Classification")
    print("  +------------------+----------------------------------+")
    print("  | Regression       | Predicts a NUMBER (e.g. Sales)   |")
    print("  | Classification   | Predicts a CATEGORY (Yes/No)     |")
    print("  +------------------+----------------------------------+")
    print("  | Reg Metrics      | MSE, MAE, RMSE, R2               |")
    print("  | Class Metrics    | Accuracy, Confusion Matrix        |")
    print("  +------------------+----------------------------------+")

    ConfusionMatrixDisplay(cm, display_labels=['Not Profitable', 'Profitable']).plot(cmap='Oranges')
    plt.title('Task 12 : Classification Evaluation', fontweight='bold')
    plt.tight_layout()
    save_and_show('task12_classification_eval.png')


# ==============================================================
#  TASK 13 : Data Visualization (All Plot Types)
# ==============================================================
def task13():
    if not check_data(): return
    print("\n========== TASK 13 : Data Visualization ==========")
    print("  13a. Univariate Plots   (Histogram + KDE)")
    print("  13b. Bivariate Plots    (Scatter + Trend Line)")
    print("  13c. Multivariate Plots (Pairplot + Heatmap)")
    print("  13d. Distribution Plots (Normal, Skewness, Log Transform)")
    choice = input("  Your choice (13a / 13b / 13c / 13d) : ").strip().lower()

    num_cols = get_num_cols(['Sales', 'Profit', 'Quantity', 'Discount'])

    if choice == '13a':
        fig, axes = plt.subplots(len(num_cols), 2, figsize=(12, 4 * len(num_cols)))
        for i, col in enumerate(num_cols):
            data = df[col].dropna()
            sns.histplot(data, bins=30, kde=True, ax=axes[i, 0], color='steelblue')
            axes[i, 0].set_title(f'Histogram + KDE : {col}')
            axes[i, 0].set_xlabel(col)
            axes[i, 1].boxplot(data, patch_artist=True, boxprops=dict(facecolor='lightcyan'))
            axes[i, 1].set_title(f'Boxplot : {col}')
            axes[i, 1].set_ylabel(col)
        plt.suptitle('Task 13a : Univariate Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_and_show('task13a_univariate.png')

    elif choice == '13b':
        pairs = [('Sales', 'Profit'), ('Quantity', 'Sales'), ('Discount', 'Profit')]
        pairs = [(a, b) for a, b in pairs if a in df.columns and b in df.columns]
        fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5))
        if len(pairs) == 1:
            axes = [axes]
        for ax, (x, y) in zip(axes, pairs):
            ax.scatter(df[x], df[y], alpha=0.35, s=15, color='mediumseagreen',
                       edgecolors='k', linewidths=0.2)
            z = np.polyfit(df[x].dropna(), df[y].dropna(), 1)
            p = np.poly1d(z)
            sorted_x = np.sort(df[x].dropna())
            ax.plot(sorted_x, p(sorted_x), 'r--', linewidth=1.5, label='Trend')
            ax.set_xlabel(x); ax.set_ylabel(y)
            ax.set_title(f'{x} vs {y}'); ax.legend()
        plt.suptitle('Task 13b : Bivariate Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_and_show('task13b_bivariate.png')

    elif choice == '13c':
        hue = 'Category' if 'Category' in df.columns else None
        plot_df = df[num_cols + ([hue] if hue else [])].dropna()
        sns.pairplot(plot_df, hue=hue, diag_kind='kde', plot_kws={'alpha': 0.4})
        plt.suptitle('Task 13c : Multivariate Pairplot', y=1.01, fontsize=13, fontweight='bold')
        save_and_show('task13c_pairplot.png')
        plt.figure(figsize=(7, 5))
        sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f',
                    cmap='coolwarm', linewidths=0.5, square=True)
        plt.title('Task 13c : Correlation Heatmap', fontweight='bold')
        plt.tight_layout()
        save_and_show('task13c_heatmap.png')

    elif choice == '13d':
        fig, axes = plt.subplots(len(num_cols), 2, figsize=(12, 4 * len(num_cols)))
        for i, col in enumerate(num_cols):
            data = df[col].dropna()
            sns.histplot(data, kde=True, ax=axes[i, 0], color='tomato')
            axes[i, 0].set_title(f'{col} : Original  (Skew={data.skew():.2f})')
            if (data > 0).all():
                log_data = np.log1p(data)
                sns.histplot(log_data, kde=True, ax=axes[i, 1], color='steelblue')
                axes[i, 1].set_title(f'{col} : Log Transform (Skew={log_data.skew():.2f})')
            else:
                axes[i, 1].set_title(f'{col} : Log skipped (has 0 or negatives)')
                axes[i, 1].text(0.3, 0.5, 'N/A', transform=axes[i, 1].transAxes, fontsize=14)
        plt.suptitle('Task 13d : Original vs Log-Transformed Distribution',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        save_and_show('task13d_distribution.png')
    else:
        print("  Invalid choice.")


# ==============================================================
#  TASK 14 : K-Means Clustering (Unsupervised Learning)
# ==============================================================
def task14():
    if not check_data(): return
    print("\n========== TASK 14 : K-Means Clustering (Unsupervised) ==========")

    # What is K-Means?
    # → Groups similar data points together into K clusters
    # → No labels needed — the algorithm finds natural groups on its own
    # → We use Sales, Profit, Discount, Quantity as features

    required = ['Sales', 'Profit', 'Discount', 'Quantity']
    cols = get_num_cols(required)

    if len(cols) < 2:
        print(f"  [!] Need at least 2 of these columns: {required}")
        return

    print(f"\n  Using columns for clustering : {cols}")

    # Step 1 : Clean data and scale it
    # Scaling is CRITICAL for K-Means — large values dominate small ones without it
    X_scaled, clean_df = get_clean_scaled_data(cols)
    print(f"  Rows used for clustering : {len(X_scaled)}")

    # ----------------------------------------------------------
    # Step 2 : Elbow Method — find the best number of clusters (K)
    # We try K from 2 to 10 and plot inertia (sum of distances from cluster center)
    # The "elbow" point = best K — after that, adding more clusters gives little benefit
    # ----------------------------------------------------------
    print("\n  Running Elbow Method to find best K (this may take a moment)...")

    inertia_values = []
    k_range = range(2, 11)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertia_values.append(kmeans.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), inertia_values, marker='o', color='royalblue',
             linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia (Sum of Squared Distances)')
    plt.title('Elbow Method — Find Optimal K for K-Means', fontweight='bold')
    plt.xticks(list(k_range))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_and_show('task14_elbow_method.png')

    # ----------------------------------------------------------
    # Step 3 : Silhouette Score — another way to find best K
    # Score range: -1 to +1
    # Higher = clusters are well separated and compact (better)
    # ----------------------------------------------------------
    print("\n  Calculating Silhouette Scores for each K :")
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        silhouette_scores.append(score)
        print(f"    K={k}  →  Silhouette Score = {score:.4f}")

    # Best K = highest silhouette score
    best_k = list(k_range)[np.argmax(silhouette_scores)]
    print(f"\n  Best K (highest Silhouette Score) = {best_k}")

    # Plot Silhouette Scores
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), silhouette_scores, marker='s', color='darkorange',
             linewidth=2, markersize=8)
    plt.axvline(x=best_k, color='red', linestyle='--', label=f'Best K = {best_k}')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs K — Higher is Better', fontweight='bold')
    plt.xticks(list(k_range))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_and_show('task14_silhouette_scores.png')

    # ----------------------------------------------------------
    # Step 4 : Run K-Means with the Best K
    # ----------------------------------------------------------
    print(f"\n  Running K-Means with K = {best_k} ...")
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels = final_kmeans.fit_predict(X_scaled)

    # Add cluster labels back to the cleaned data
    clean_df = clean_df.copy()
    clean_df['Cluster'] = cluster_labels

    # ----------------------------------------------------------
    # Step 5 : Cluster Profile — what does each cluster look like?
    # We compute mean of each column per cluster
    # ----------------------------------------------------------
    print(f"\n  Cluster Profile (Mean values per cluster) :")
    cluster_profile = clean_df.groupby('Cluster')[cols].mean().round(2)
    print(cluster_profile.to_string())

    print(f"\n  Cluster Sizes :")
    print(clean_df['Cluster'].value_counts().sort_index().to_string())

    # ----------------------------------------------------------
    # Step 6 : Visualize Clusters using Sales vs Profit
    # ----------------------------------------------------------
    plot_x = 'Sales' if 'Sales' in cols else cols[0]
    plot_y = 'Profit' if 'Profit' in cols else cols[1]

    colors_list = ['royalblue', 'darkorange', 'green', 'red',
                   'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left : Cluster scatter plot (Sales vs Profit)
    for cluster_id in sorted(clean_df['Cluster'].unique()):
        mask = clean_df['Cluster'] == cluster_id
        axes[0].scatter(
            clean_df.loc[mask, plot_x],
            clean_df.loc[mask, plot_y],
            s=20, alpha=0.5,
            color=colors_list[cluster_id % len(colors_list)],
            label=f'Cluster {cluster_id}'
        )

    # Plot cluster centers (in original scale)
    centers_original = final_kmeans.cluster_centers_
    # We only inverse-scale for display — refit scaler on clean data
    from sklearn.preprocessing import StandardScaler as SS
    sc2 = SS()
    sc2.fit(clean_df[cols])
    centers_inv = sc2.inverse_transform(centers_original)
    centers_df  = pd.DataFrame(centers_inv, columns=cols)

    axes[0].scatter(
        centers_df[plot_x], centers_df[plot_y],
        s=200, c='black', marker='X', label='Centroids', zorder=5
    )
    axes[0].set_xlabel(plot_x)
    axes[0].set_ylabel(plot_y)
    axes[0].set_title(f'K-Means Clusters (K={best_k})\n{plot_x} vs {plot_y}', fontweight='bold')
    axes[0].legend()

    # Right : Bar chart of cluster sizes
    cluster_counts = clean_df['Cluster'].value_counts().sort_index()
    bar_colors = [colors_list[i % len(colors_list)] for i in cluster_counts.index]
    axes[1].bar([f'Cluster {i}' for i in cluster_counts.index],
                cluster_counts.values, color=bar_colors, edgecolor='black')
    axes[1].set_xlabel('Cluster')
    axes[1].set_ylabel('Number of Data Points')
    axes[1].set_title('Cluster Size Distribution', fontweight='bold')
    for i, v in enumerate(cluster_counts.values):
        axes[1].text(i, v + 5, str(v), ha='center', fontweight='bold')

    plt.suptitle(f'Task 14 : K-Means Clustering  (K = {best_k})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_and_show('task14_kmeans_clusters.png')

    # ----------------------------------------------------------
    # Step 7 : Cluster Heatmap — average values per cluster
    # ----------------------------------------------------------
    plt.figure(figsize=(8, 4))
    sns.heatmap(cluster_profile.T, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=0.5, cbar_kws={'label': 'Mean Value'})
    plt.title(f'Cluster Profile Heatmap (K={best_k})\nMean of each feature per cluster',
              fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Feature')
    plt.tight_layout()
    save_and_show('task14_cluster_heatmap.png')

    print("\n  K-Means Summary :")
    print(f"  - Best K found   : {best_k}")
    print(f"  - Best Silhouette: {max(silhouette_scores):.4f} (closer to 1.0 = better separation)")
    print("  - Each cluster represents a group of orders with similar Sales/Profit/Discount patterns")
    print("  - Centroid = center point of each cluster (shown as X on the plot)")


# ==============================================================
#  TASK 15 : Hierarchical Clustering (Unsupervised Learning)
# ==============================================================
def task15():
    if not check_data(): return
    print("\n========== TASK 15 : Hierarchical Clustering (Unsupervised) ==========")

    # What is Hierarchical Clustering?
    # → Builds a tree of clusters from bottom-up (Agglomerative)
    # → Starts with each point as its own cluster, then merges closest ones
    # → No need to specify K in advance — the dendrogram shows all possible cuts
    # → Dendrogram = tree diagram showing how clusters were merged step by step

    required = ['Sales', 'Profit', 'Discount', 'Quantity']
    cols = get_num_cols(required)

    if len(cols) < 2:
        print(f"  [!] Need at least 2 of these columns: {required}")
        return

    print(f"\n  Using columns : {cols}")

    # Step 1 : Clean and scale data
    X_scaled, clean_df = get_clean_scaled_data(cols)

    # We use a sample for the dendrogram (full data makes it unreadable)
    # Sample size: 200 rows or all rows if less than 200
    sample_size = min(200, len(X_scaled))
    np.random.seed(42)
    sample_idx = np.random.choice(len(X_scaled), size=sample_size, replace=False)
    X_sample   = X_scaled[sample_idx]

    print(f"  Rows used : {len(X_scaled)} (Dendrogram uses sample of {sample_size})")

    # ----------------------------------------------------------
    # Step 2 : Build Dendrogram using Ward linkage
    # Ward linkage = minimizes variance within each merged cluster
    # It gives the most compact and balanced clusters
    # ----------------------------------------------------------
    print("\n  Building Dendrogram (Ward Linkage)...")
    linkage_matrix = linkage(X_sample, method='ward')

    plt.figure(figsize=(14, 6))
    dendrogram(
        linkage_matrix,
        truncate_mode='lastp',   # show only last p merges to keep it readable
        p=30,                    # show last 30 merges
        leaf_rotation=90,
        leaf_font_size=8,
        color_threshold=0.7 * max(linkage_matrix[:, 2]),  # colour by height
        show_contracted=True
    )
    plt.title('Hierarchical Clustering — Dendrogram (Ward Linkage)',
              fontsize=13, fontweight='bold')
    plt.xlabel('Data Points (or cluster size in brackets)')
    plt.ylabel('Distance (how different the clusters are)')
    plt.tight_layout()
    save_and_show('task15_dendrogram.png')

    # ----------------------------------------------------------
    # Step 3 : Use Silhouette Scores to find best number of clusters
    # We test 2 to 7 clusters using AgglomerativeClustering
    # ----------------------------------------------------------
    print("\n  Finding best number of clusters using Silhouette Score :")
    k_range = range(2, 8)
    silhouette_scores = []

    for k in k_range:
        agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
        labels = agg.fit_predict(X_scaled)
        score  = silhouette_score(X_scaled, labels)
        silhouette_scores.append(score)
        print(f"    K={k}  →  Silhouette Score = {score:.4f}")

    best_k = list(k_range)[np.argmax(silhouette_scores)]
    print(f"\n  Best K = {best_k}  (Silhouette Score = {max(silhouette_scores):.4f})")

    # ----------------------------------------------------------
    # Step 4 : Final model with best K
    # ----------------------------------------------------------
    final_agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
    cluster_labels = final_agg.fit_predict(X_scaled)

    clean_df = clean_df.copy()
    clean_df['Cluster'] = cluster_labels

    # Cluster profile
    print(f"\n  Cluster Profile (Mean values per cluster) :")
    cluster_profile = clean_df.groupby('Cluster')[cols].mean().round(2)
    print(cluster_profile.to_string())

    print(f"\n  Cluster Sizes :")
    print(clean_df['Cluster'].value_counts().sort_index().to_string())

    # ----------------------------------------------------------
    # Step 5 : Visualize Clusters
    # ----------------------------------------------------------
    plot_x = 'Sales'  if 'Sales'  in cols else cols[0]
    plot_y = 'Profit' if 'Profit' in cols else cols[1]

    colors_list = ['royalblue', 'darkorange', 'green', 'red',
                   'purple', 'brown', 'pink', 'cyan']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left : Cluster scatter plot
    for cluster_id in sorted(clean_df['Cluster'].unique()):
        mask = clean_df['Cluster'] == cluster_id
        axes[0].scatter(
            clean_df.loc[mask, plot_x],
            clean_df.loc[mask, plot_y],
            s=20, alpha=0.5,
            color=colors_list[cluster_id % len(colors_list)],
            label=f'Cluster {cluster_id}'
        )
    axes[0].set_xlabel(plot_x)
    axes[0].set_ylabel(plot_y)
    axes[0].set_title(f'Hierarchical Clusters (K={best_k})\n{plot_x} vs {plot_y}',
                      fontweight='bold')
    axes[0].legend()

    # Right : Silhouette Score plot
    axes[1].plot(list(k_range), silhouette_scores, marker='o',
                 color='teal', linewidth=2, markersize=8)
    axes[1].axvline(x=best_k, color='red', linestyle='--', label=f'Best K = {best_k}')
    axes[1].set_xlabel('Number of Clusters (K)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score vs K', fontweight='bold')
    axes[1].set_xticks(list(k_range))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'Task 15 : Hierarchical Clustering  (Best K = {best_k})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_and_show('task15_hierarchical_clusters.png')

    # ----------------------------------------------------------
    # Step 6 : Cluster Profile Heatmap
    # ----------------------------------------------------------
    plt.figure(figsize=(8, 4))
    sns.heatmap(cluster_profile.T, annot=True, fmt='.1f', cmap='Blues',
                linewidths=0.5, cbar_kws={'label': 'Mean Value'})
    plt.title(f'Cluster Profile Heatmap — Hierarchical (K={best_k})', fontweight='bold')
    plt.xlabel('Cluster')
    plt.ylabel('Feature')
    plt.tight_layout()
    save_and_show('task15_hierarchical_heatmap.png')

    print("\n  Hierarchical Clustering Summary :")
    print(f"  - Method used      : Agglomerative (bottom-up), Ward Linkage")
    print(f"  - Best K found     : {best_k}")
    print(f"  - Silhouette Score : {max(silhouette_scores):.4f}")
    print("  - Dendrogram shows how individual points were merged step by step")
    print("  - Ward Linkage creates the most compact balanced clusters")


# ==============================================================
#  TASK 16 : PCA - Principal Component Analysis (Unsupervised)
# ==============================================================
def task16():
    if not check_data(): return
    print("\n========== TASK 16 : PCA — Principal Component Analysis ==========")

    # What is PCA?
    # → Reduces many columns into fewer "components" while keeping the most information
    # → Example: 4 columns (Sales, Profit, Discount, Quantity) → 2 components
    # → Useful to visualize high-dimensional data in 2D or 3D
    # → Components are combinations of original columns that capture maximum variance

    required = ['Sales', 'Profit', 'Discount', 'Quantity']
    cols = get_num_cols(required)

    if len(cols) < 3:
        print(f"  [!] Need at least 3 of these columns: {required}")
        return

    print(f"\n  Using columns : {cols}")

    # Step 1 : Clean and scale data
    X_scaled, clean_df = get_clean_scaled_data(cols)
    print(f"  Rows used for PCA : {len(X_scaled)}")

    # ----------------------------------------------------------
    # Step 2 : Run PCA on all components first
    # We check how much variance each component explains
    # ----------------------------------------------------------
    pca_full = PCA(n_components=len(cols), random_state=42)
    pca_full.fit(X_scaled)

    explained_var   = pca_full.explained_variance_ratio_             # each component's share
    cumulative_var  = np.cumsum(explained_var)                       # running total

    print("\n  Explained Variance per Component :")
    for i, (ev, cv) in enumerate(zip(explained_var, cumulative_var), 1):
        bar = '█' * int(ev * 40)
        print(f"    PC{i} : {ev*100:.2f}%  (Cumulative: {cv*100:.2f}%)  {bar}")

    # ----------------------------------------------------------
    # Step 3 : Scree Plot — shows how much each component explains
    # The "elbow" tells us how many components are enough
    # ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    component_labels = [f'PC{i+1}' for i in range(len(cols))]

    # Left : Individual explained variance (Scree Plot)
    axes[0].bar(component_labels, explained_var * 100, color='steelblue',
                edgecolor='navy', alpha=0.85)
    axes[0].set_xlabel('Principal Component')
    axes[0].set_ylabel('Explained Variance (%)')
    axes[0].set_title('Scree Plot — Variance Explained by Each Component',
                      fontweight='bold')
    for i, v in enumerate(explained_var):
        axes[0].text(i, v * 100 + 0.5, f'{v*100:.1f}%', ha='center',
                     fontsize=9, fontweight='bold')

    # Right : Cumulative variance
    axes[1].plot(component_labels, cumulative_var * 100,
                 marker='o', color='darkorange', linewidth=2, markersize=9)
    axes[1].axhline(y=90, color='red', linestyle='--', alpha=0.7, label='90% threshold')
    axes[1].axhline(y=95, color='green', linestyle='--', alpha=0.7, label='95% threshold')
    axes[1].set_xlabel('Principal Component')
    axes[1].set_ylabel('Cumulative Explained Variance (%)')
    axes[1].set_title('Cumulative Variance — How many PCs are enough?', fontweight='bold')
    axes[1].legend()
    axes[1].set_ylim([0, 105])
    axes[1].grid(True, alpha=0.3)
    for i, v in enumerate(cumulative_var):
        axes[1].text(i, v * 100 + 1.5, f'{v*100:.1f}%', ha='center',
                     fontsize=9, fontweight='bold')

    plt.suptitle('Task 16 : PCA — Explained Variance Analysis',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_and_show('task16_pca_variance.png')

    # ----------------------------------------------------------
    # Step 4 : Show Component Loadings
    # Loadings tell us how much each original column contributes to each PC
    # High positive = column pushes PC in positive direction
    # High negative = column pushes PC in negative direction
    # ----------------------------------------------------------
    loadings_df = pd.DataFrame(
        pca_full.components_,
        columns=cols,
        index=[f'PC{i+1}' for i in range(len(cols))]
    )
    print("\n  Component Loadings (how each original column contributes to each PC) :")
    print(loadings_df.round(4).to_string())

    # Loadings Heatmap
    plt.figure(figsize=(8, 4))
    sns.heatmap(loadings_df, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, linewidths=0.5,
                cbar_kws={'label': 'Loading (contribution)'})
    plt.title('PCA Component Loadings — How much each feature contributes',
              fontweight='bold')
    plt.ylabel('Principal Component')
    plt.xlabel('Original Feature')
    plt.tight_layout()
    save_and_show('task16_pca_loadings.png')

    # ----------------------------------------------------------
    # Step 5 : Reduce to 2 components and visualize in 2D
    # This lets us see the whole dataset in one scatter plot
    # ----------------------------------------------------------
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d   = pca_2d.fit_transform(X_scaled)

    pc1_var = pca_2d.explained_variance_ratio_[0] * 100
    pc2_var = pca_2d.explained_variance_ratio_[1] * 100

    print(f"\n  2D PCA Results :")
    print(f"  PC1 explains : {pc1_var:.2f}% of variance")
    print(f"  PC2 explains : {pc2_var:.2f}% of variance")
    print(f"  Together     : {pc1_var + pc2_var:.2f}% of total variance")

    # Colour the 2D plot by Category if available, else by Profit level
    if 'Category' in df.columns:
        # Get category for each row in clean_df
        category_col = df.loc[clean_df.index, 'Category'].values
        unique_cats  = pd.Series(category_col).unique()
        cat_colors   = ['royalblue', 'darkorange', 'green', 'red', 'purple']

        plt.figure(figsize=(9, 7))
        for i, cat in enumerate(unique_cats):
            mask = category_col == cat
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                        s=20, alpha=0.5,
                        color=cat_colors[i % len(cat_colors)],
                        label=str(cat))
        plt.legend(title='Category', markerscale=2)
        colour_label = 'coloured by Category'
    else:
        # Colour by Profit — negative=red, positive=green
        profit_vals = clean_df['Profit'].values if 'Profit' in cols else np.zeros(len(X_2d))
        plt.figure(figsize=(9, 7))
        sc = plt.scatter(X_2d[:, 0], X_2d[:, 1],
                         c=profit_vals, cmap='RdYlGn', s=20, alpha=0.5)
        plt.colorbar(sc, label='Profit')
        colour_label = 'coloured by Profit'

    plt.xlabel(f'PC1  ({pc1_var:.1f}% variance explained)')
    plt.ylabel(f'PC2  ({pc2_var:.1f}% variance explained)')
    plt.title(f'PCA — 2D Projection of Dataset\n({colour_label})', fontweight='bold')
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    save_and_show('task16_pca_2d_scatter.png')

    # ----------------------------------------------------------
    # Step 6 : Combine PCA with K-Means Clustering (bonus visualization)
    # Run K-Means on the 2D PCA data and show clusters on the 2D plot
    # ----------------------------------------------------------
    print("\n  Running K-Means on PCA-reduced data for visualization...")

    # Find best K using silhouette on 2D PCA data
    sil_scores_pca = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lb = km.fit_predict(X_2d)
        sil_scores_pca.append(silhouette_score(X_2d, lb))

    best_k_pca = range(2, 7)[np.argmax(sil_scores_pca)]

    km_final  = KMeans(n_clusters=best_k_pca, random_state=42, n_init=10)
    km_labels = km_final.fit_predict(X_2d)
    centroids = km_final.cluster_centers_

    clr_list = ['royalblue', 'darkorange', 'green', 'red', 'purple', 'brown']

    plt.figure(figsize=(9, 7))
    for cid in range(best_k_pca):
        mask = km_labels == cid
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    s=20, alpha=0.5, color=clr_list[cid % len(clr_list)],
                    label=f'Cluster {cid}')

    plt.scatter(centroids[:, 0], centroids[:, 1],
                s=250, c='black', marker='X', zorder=5, label='Centroids')

    plt.xlabel(f'PC1  ({pc1_var:.1f}% variance explained)')
    plt.ylabel(f'PC2  ({pc2_var:.1f}% variance explained)')
    plt.title(f'PCA + K-Means Clustering (K={best_k_pca}) on 2D PCA Space',
              fontweight='bold')
    plt.legend(markerscale=2)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    save_and_show('task16_pca_kmeans.png')

    print("\n  PCA Summary :")
    print(f"  - Original features   : {len(cols)} columns")
    print(f"  - After PCA (2D)      : 2 components")
    print(f"  - Variance retained   : {pc1_var + pc2_var:.2f}%")
    print(f"  - PC1 captures        : {pc1_var:.2f}% — the most important pattern")
    print(f"  - PC2 captures        : {pc2_var:.2f}% — second most important pattern")
    print("  - Loadings heatmap shows which original features drive each component")
    print("  - 2D scatter shows the full dataset in two dimensions")


# ==============================================================
#  MAIN MENU
# ==============================================================
def main_menu():
    menu = """
  ╔════════════════════════════════════════════════════════════╗
  ║         Course 602 - Data Analytics using Python           ║
  ║            Superstore Sales - Menu Driven Program          ║
  ╠════════════════════════════════════════════════════════════╣
  ║                  --- SUPERVISED LEARNING ---               ║
  ║  1  →  Task  1 : Data Understanding                        ║
  ║  2  →  Task  2 : EDA (Uni / Bi / Multivariate)             ║
  ║  3  →  Task  3 : Missing Values & Outliers                 ║
  ║  4  →  Task  4 : Spread of Data                            ║
  ║  5  →  Task  5 : Automated EDA                             ║
  ║  6  →  Task  6 : Regression Analysis                       ║
  ║  7  →  Task  7 : Supervised Learning (SLR, MLR, LR)        ║
  ║  9  →  Task  9 : Overfitting & Underfitting                ║
  ║  10 →  Task 10 : Classification                            ║
  ║  11 →  Task 11 : Model Evaluation (Regression)             ║
  ║  12 →  Task 12 : Model Evaluation (Classification)         ║
  ║  13 →  Task 13 : Data Visualization                        ║
  ╠════════════════════════════════════════════════════════════╣
  ║                 --- UNSUPERVISED LEARNING ---              ║
  ║  14 →  Task 14 : K-Means Clustering                        ║
  ║  15 →  Task 15 : Hierarchical Clustering + Dendrogram      ║
  ║  16 →  Task 16 : PCA (Dimensionality Reduction)            ║
  ╠════════════════════════════════════════════════════════════╣
  ║  0  →  Exit                                                ║
  ╚════════════════════════════════════════════════════════════╝
"""
    task_map = {
        '1':  task1,  '2':  task2,  '3':  task3,  '4':  task4,
        '5':  task5,  '6':  task6,  '7':  task7,  '9':  task9,
        '10': task10, '11': task11, '12': task12, '13': task13,
        '14': task14, '15': task15, '16': task16,
    }

    while True:
        print(menu)
        choice = input("  Enter your choice : ").strip()

        if choice == '0':
            print("\n  Goodbye!\n")
            break
        elif choice in task_map:
            task_map[choice]()
            input("\n  Press Enter to return to menu...")
        else:
            print("  [!] Invalid choice. Enter a number from the menu.")


# ==============================================================
#  START
# ==============================================================
if __name__ == "__main__":
    main_menu()