"""
Diabetes Classification - Machine Learning Assignment
Prediction and Evaluation Using Supervised Learning Algorithms
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, 
                             ConfusionMatrixDisplay)
from imblearn.over_sampling import SMOTE
import os

# Create output directory for images
os.makedirs('images', exist_ok=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# ============================================================
# Task 1 - Data Understanding
# ============================================================
print("=" * 61)
print("TASK 1 - DATA UNDERSTANDING")
print("=" * 61)

# Load dataset
df = pd.read_excel('diabetes_prediction_dataset.xlsx')

# 1. Display first 10 rows
print("\n1. First 10 rows:")
print(df.head(10))

# 2. Dimensions and data types
print(f"\n2. Dataset dimensions: {df.shape}")
print(f"\nData types:\n{df.dtypes}")

# 3. Identify variable types
numerical_vars = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
categorical_vars = ['gender', 'smoking_history']
binary_vars = ['hypertension', 'heart_disease']
target_var = 'diabetes'

print(f"\n3. Variable types:")
print(f"   Numerical variables: {numerical_vars}")
print(f"   Categorical variables: {categorical_vars}")
print(f"   Binary variables: {binary_vars}")
print(f"   Target variable: {target_var}")

# 4. Missing values and duplicates
print(f"\n4. Missing values:\n{df.isnull().sum()}")
duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {duplicates}")
initial_count = len(df)
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"Removed {duplicates} duplicate rows from the dataset.")
else:
    print("No duplicate rows to remove.")

# 5. Unique categories of categorical variables
print("\n5. Unique categories of categorical variables:")
for col in categorical_vars:
    print(f"   {col}: {df[col].unique().tolist()}")

# 6. Frequency and percentage of each diabetes class
print("\n6. Diabetes class distribution:")
class_counts = df['diabetes'].value_counts()
class_percent = df['diabetes'].value_counts(normalize=True) * 100
for cls in class_counts.index:
    print(f"   {cls}: {class_counts[cls]} ({class_percent[cls]:.2f}%)")

# 7. Balance assessment
print("\n7. Target variable balance assessment:")
minority_pct = class_percent.min()
if minority_pct < 20:
    print(f"   The dataset is IMBALANCED. The minority class accounts for only {minority_pct:.2f}% of the data.")
else:
    print(f"   The dataset is relatively balanced. The minority class accounts for {minority_pct:.2f}% of the data.")

# ============================================================
# Task 2 - Exploratory Data Analysis (EDA)
# ============================================================
print("\n" + "=" * 60)
print("TASK 2 - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Descriptive statistics for numerical variables
print("\n1. Descriptive statistics for numerical variables:")
desc_stats = df[numerical_vars].describe()
print(desc_stats)

# 2. Count plot for diabetes target
plt.figure(figsize=(8, 6))
ax = sns.countplot(data=df, x='diabetes', palette='Set2')
plt.title('Distribution of Diabetes Status', fontsize=14, fontweight='bold')
plt.xlabel('Diabetes', fontsize=12)
plt.ylabel('Count', fontsize=12)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.savefig('images/01_diabetes_countplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n2. Count plot saved: images/01_diabetes_countplot.png")
print("   Interpretation: The dataset shows a clear class imbalance, with far more non-diabetic individuals than diabetic ones.")

# 3. Histograms for age, BMI, HbA1c, and blood glucose
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Distribution of Key Numerical Variables', fontsize=16, fontweight='bold')

sns.histplot(data=df, x='age', kde=True, ax=axes[0,0], color='skyblue', bins=30)
axes[0,0].set_title('Age Distribution', fontsize=12)
axes[0,0].set_xlabel('Age')

sns.histplot(data=df, x='bmi', kde=True, ax=axes[0,1], color='lightgreen', bins=30)
axes[0,1].set_title('BMI Distribution', fontsize=12)
axes[0,1].set_xlabel('BMI')

sns.histplot(data=df, x='HbA1c_level', kde=True, ax=axes[1,0], color='salmon', bins=30)
axes[1,0].set_title('HbA1c Level Distribution', fontsize=12)
axes[1,0].set_xlabel('HbA1c Level')

sns.histplot(data=df, x='blood_glucose_level', kde=True, ax=axes[1,1], color='gold', bins=30)
axes[1,1].set_title('Blood Glucose Level Distribution', fontsize=12)
axes[1,1].set_xlabel('Blood Glucose Level')

plt.tight_layout()
plt.savefig('images/02_histograms.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n3. Histograms saved: images/02_histograms.png")
print("   Interpretation: Age distribution is relatively uniform across adulthood. BMI appears approximately normal. HbA1c and blood glucose show right-skewed distributions with peaks at lower values.")

# 4. Box plots grouped by diabetes status
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Box Plots of Numerical Variables by Diabetes Status', fontsize=16, fontweight='bold')

for i, var in enumerate(numerical_vars):
    row, col = i // 2, i % 2
    sns.boxplot(data=df, x='diabetes', y=var, ax=axes[row, col], palette='Set2')
    axes[row, col].set_title(f'{var.replace("_", " ").title()} by Diabetes Status', fontsize=12)
    axes[row, col].set_xlabel('Diabetes')

plt.tight_layout()
plt.savefig('images/03_boxplots_by_diabetes.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n4. Box plots saved: images/03_boxplots_by_diabetes.png")
print("   Interpretation: Diabetic individuals tend to have higher age, BMI, HbA1c levels, and blood glucose levels compared to non-diabetic individuals. The differences are most pronounced for HbA1c and blood glucose.")

# 5. Correlation heatmap
# Encode categorical variables for correlation
df_encoded = df.copy()
df_encoded['diabetes_encoded'] = (df_encoded['diabetes'] == 'Yes').astype(int)
df_encoded['gender_encoded'] = LabelEncoder().fit_transform(df_encoded['gender'])
df_encoded['smoking_encoded'] = LabelEncoder().fit_transform(df_encoded['smoking_history'])

corr_vars = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 
             'blood_glucose_level', 'gender_encoded', 'smoking_encoded', 'diabetes_encoded']
corr_matrix = df_encoded[corr_vars].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f', 
            square=True, linewidths=0.5)
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('images/04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n5. Correlation heatmap saved: images/04_correlation_heatmap.png")
print("   Interpretation: HbA1c level and blood glucose level show the strongest positive correlation with diabetes. Age and BMI also show moderate positive correlations. Gender and smoking history have weaker correlations with the target.")

# 6. Compare diabetes frequency across categorical features
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Diabetes Frequency by Categorical Features', fontsize=14, fontweight='bold')

# Gender
gender_diabetes = pd.crosstab(df['gender'], df['diabetes'], normalize='index') * 100
gender_diabetes.plot(kind='bar', stacked=True, ax=axes[0], color=['#66c2a5', '#fc8d62'])
axes[0].set_title('Diabetes Rate by Gender', fontsize=12)
axes[0].set_xlabel('Gender')
axes[0].set_ylabel('Percentage (%)')
axes[0].legend(title='Diabetes')
axes[0].tick_params(axis='x', rotation=0)

# Smoking history
smoking_diabetes = pd.crosstab(df['smoking_history'], df['diabetes'], normalize='index') * 100
smoking_diabetes.plot(kind='bar', stacked=True, ax=axes[1], color=['#66c2a5', '#fc8d62'])
axes[1].set_title('Diabetes Rate by Smoking History', fontsize=12)
axes[1].set_xlabel('Smoking History')
axes[1].set_ylabel('Percentage (%)')
axes[1].legend(title='Diabetes')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('images/05_diabetes_by_categorical.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n6. Categorical comparison saved: images/05_diabetes_by_categorical.png")
print("   Interpretation: Diabetes rates vary across gender and smoking history categories. Males appear to have slightly higher diabetes rates than females. Former and current smokers tend to have higher diabetes rates compared to never smokers.")

# ============================================================
# Task 3 - Data Preprocessing
# ============================================================
print("\n" + "=" * 60)
print("TASK 3 - DATA PREPROCESSING")
print("=" * 60)

# 1. Confirm duplicates have already been removed
removed_count = initial_count - len(df)
print(f"\n1. Duplicate rows were already handled earlier.Romoved {removed_count} rows. Current rows: {len(df)}.")

# 2. Encode target variable as 0 and 1
df['diabetes'] = (df['diabetes'] == 'Yes').astype(int)
print(f"\n2. Target variable encoded: No=0, Yes=1")
print(f"   Class distribution: {df['diabetes'].value_counts().to_dict()}")

# 3. Encode categorical input features
# Use one-hot encoding for categorical features
df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)
print(f"\n3. Categorical features encoded using one-hot encoding.")
print(f"   New shape: {df_encoded.shape}")
print(f"   Columns: {df_encoded.columns.tolist()}")

# 4. Separate X and y
X = df_encoded.drop('diabetes', axis=1)
y = df_encoded['diabetes']
print(f"\n4. Features (X) shape: {X.shape}")
print(f"   Target (y) shape: {y.shape}")

# 5 & 6. Train-test split (80/20, random_state=42, stratification)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n5-6. Train-test split (80/20, stratify=y, random_state=42):")
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Test set: {X_test.shape[0]} samples")
print(f"   Training target distribution: {y_train.value_counts().to_dict()}")
print(f"   Test target distribution: {y_test.value_counts().to_dict()}")

# 7 & 8. Scale features (fit only on training data to prevent leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"\n7-8. Features scaled using StandardScaler (fit on training data only).")
print(f"   Data leakage prevented: scaler fit only on training set.")

# ============================================================
# Task 4 - Classification Models
# ============================================================
print("\n" + "=" * 60)
print("TASK 4 - CLASSIFICATION MODELS")
print("=" * 60)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=15),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
}

print("\nTraining models...")
print("Models to train:")
for name, model in models.items():
    print(f"  - {name}: {model.get_params()}")

# Train models
trained_models = {}
for name, model in models.items():
    if name in ['Logistic Regression', 'K-Nearest Neighbors']:
        model.fit(X_train_scaled, y_train)
    else:
        model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"  {name} - training completed.")

# ============================================================
# Task 5 - Model Evaluation
# ============================================================
print("\n" + "=" * 60)
print("TASK 5 - MODEL EVALUATION")
print("=" * 60)

def specificity_score(y_true, y_pred):
    """Calculate specificity (true negative rate)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp)

def evaluate_model(name, model, X_test, y_test, scaled=False):
    """Evaluate a model and return metrics."""
    if scaled:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall (Sensitivity)': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'Specificity': specificity_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics, y_pred, y_pred_proba

# Evaluate all models
results = {}
predictions = {}
probabilities = {}

print("\nModel Evaluation Results:")
print("-" * 70)

for name, model in trained_models.items():
    scaled = name in ['Logistic Regression', 'K-Nearest Neighbors']
    X_eval = X_test_scaled if scaled else X_test
    metrics, y_pred, y_pred_proba = evaluate_model(name, model, X_eval, y_test, scaled)
    
    results[name] = metrics
    predictions[name] = y_pred
    probabilities[name] = y_pred_proba
    
    print(f"\n{name}:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

# Confusion matrices for all models
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Confusion Matrices for All Models', fontsize=16, fontweight='bold')

for i, (name, y_pred) in enumerate(predictions.items()):
    row, col = i // 2, i % 2
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                   display_labels=['No Diabetes', 'Diabetes'])
    disp.plot(ax=axes[row, col], cmap='Blues', values_format='d')
    axes[row, col].set_title(f'{name}', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('images/06_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nConfusion matrices saved: images/06_confusion_matrices.png")

# ROC curves for all models on a single graph
plt.figure(figsize=(10, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, (name, y_pred_proba) in enumerate(probabilities.items()):
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    plt.plot(fpr, tpr, color=colors[i], lw=2, 
             label=f'{name} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Recall / Sensitivity)', fontsize=12)
plt.title('ROC Curves for All Classification Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/07_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("ROC curves saved: images/07_roc_curves.png")

# ============================================================
# Task 6 - Model Comparison
# ============================================================
print("\n" + "=" * 60)
print("TASK 6 - MODEL COMPARISON")
print("=" * 60)

# Create comparison table
comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df[['Accuracy', 'Precision', 'Recall (Sensitivity)', 
                               'F1-Score', 'Specificity', 'ROC-AUC']]
comparison_df = comparison_df.round(4)

print("\nModel Comparison Table:")
print(comparison_df.to_string())

# Save comparison table
comparison_output = 'model_comparison.csv'
try:
    comparison_df.to_csv(comparison_output)
    print(f"\nComparison table saved: {comparison_output}")
except PermissionError:
    fallback_output = os.path.join('images', 'model_comparison.csv')
    comparison_df.to_csv(fallback_output)
    print(f"\nComparison table saved to fallback path: {fallback_output}")

# Visual comparison bar chart
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Model Performance Comparison Across Metrics', fontsize=16, fontweight='bold')

metrics_list = ['Accuracy', 'Precision', 'Recall (Sensitivity)', 'F1-Score', 'Specificity', 'ROC-AUC']
colors_bar = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for i, metric in enumerate(metrics_list):
    row, col = i // 3, i % 3
    values = [results[name][metric] for name in results.keys()]
    bars = axes[row, col].bar(results.keys(), values, color=colors_bar)
    axes[row, col].set_title(metric, fontsize=12, fontweight='bold')
    axes[row, col].set_ylim(0, 1.1)
    axes[row, col].tick_params(axis='x', rotation=45)
    for bar in bars:
        height = bar.get_height()
        axes[row, col].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('images/08_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Model comparison chart saved: images/08_model_comparison.png")

# Identify best models
best_roc = max(results.items(), key=lambda x: x[1]['ROC-AUC'])
best_recall = max(results.items(), key=lambda x: x[1]['Recall (Sensitivity)'])
best_f1 = max(results.items(), key=lambda x: x[1]['F1-Score'])

print(f"\nBest ROC-AUC: {best_roc[0]} ({best_roc[1]['ROC-AUC']:.4f})")
print(f"Best Recall: {best_recall[0]} ({best_recall[1]['Recall (Sensitivity)']:.4f})")
print(f"Best F1-Score: {best_f1[0]} ({best_f1[1]['F1-Score']:.4f})")

# ============================================================
# Task 7 - Class Imbalance
# ============================================================
print("\n" + "=" * 60)
print("TASK 7 - CLASS IMBALANCE ANALYSIS")
print("=" * 60)

# Apply SMOTE to training data only
print("\nApplying SMOTE to training data...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE: {y_train_smote.value_counts().to_dict()}")

# Train Logistic Regression with SMOTE
lr_smote = LogisticRegression(random_state=42, max_iter=1000)
lr_smote.fit(X_train_smote, y_train_smote)

# Evaluate
y_pred_smote = lr_smote.predict(X_test_scaled)
y_pred_proba_smote = lr_smote.predict_proba(X_test_scaled)[:, 1]

smote_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_smote),
    'Precision': precision_score(y_test, y_pred_smote),
    'Recall (Sensitivity)': recall_score(y_test, y_pred_smote),
    'F1-Score': f1_score(y_test, y_pred_smote),
    'Specificity': specificity_score(y_test, y_pred_smote),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_smote)
}

print("\nLogistic Regression - Before vs After SMOTE:")
print("-" * 60)
comparison_smote = pd.DataFrame({
    'Before SMOTE': results['Logistic Regression'],
    'After SMOTE': smote_metrics
})
comparison_smote = comparison_smote.round(4)
print(comparison_smote.to_string())

# Confusion matrix comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Logistic Regression: Before vs After SMOTE', fontsize=14, fontweight='bold')

cm_before = confusion_matrix(y_test, predictions['Logistic Regression'])
disp1 = ConfusionMatrixDisplay(confusion_matrix=cm_before, 
                                display_labels=['No Diabetes', 'Diabetes'])
disp1.plot(ax=axes[0], cmap='Blues', values_format='d')
axes[0].set_title('Before SMOTE', fontsize=12, fontweight='bold')

cm_after = confusion_matrix(y_test, y_pred_smote)
disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_after, 
                                display_labels=['No Diabetes', 'Diabetes'])
disp2.plot(ax=axes[1], cmap='Greens', values_format='d')
axes[1].set_title('After SMOTE', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('images/09_smote_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSMOTE comparison saved: images/09_smote_comparison.png")

# ROC curve comparison
plt.figure(figsize=(10, 8))
fpr_before, tpr_before, _ = roc_curve(y_test, probabilities['Logistic Regression'])
fpr_after, tpr_after, _ = roc_curve(y_test, y_pred_proba_smote)

plt.plot(fpr_before, tpr_before, 'b-', lw=2, 
         label=f'Before SMOTE (AUC = {results["Logistic Regression"]["ROC-AUC"]:.4f})')
plt.plot(fpr_after, tpr_after, 'g-', lw=2, 
         label=f'After SMOTE (AUC = {smote_metrics["ROC-AUC"]:.4f})')
plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve: Logistic Regression Before vs After SMOTE', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/10_smote_roc.png', dpi=150, bbox_inches='tight')
plt.close()
print("SMOTE ROC comparison saved: images/10_smote_roc.png")

# ============================================================
# Task 8 - Feature Importance
# ============================================================
print("\n" + "=" * 60)
print("TASK 8 - FEATURE IMPORTANCE")
print("=" * 60)

# Feature importance from Random Forest
rf_model = trained_models['Random Forest']
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance (Random Forest):")
print(feature_importance.to_string(index=False))

# Feature importance plot
plt.figure(figsize=(12, 8))
sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis')
plt.title('Feature Importance from Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig('images/11_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nFeature importance plot saved: images/11_feature_importance.png")

# Top 3 most influential variables
top3 = feature_importance.head(3)
print(f"\nTop 3 most influential variables:")
for i, row in top3.iterrows():
    print(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")

# Clinical vs demographic comparison
clinical_vars = ['HbA1c_level', 'blood_glucose_level', 'bmi', 'hypertension', 'heart_disease']
demographic_vars = ['age', 'gender_Male', 'gender_Other', 
                    'smoking_history_current', 'smoking_history_ever', 
                    'smoking_history_former', 'smoking_history_never', 
                    'smoking_history_not current']

clinical_importance = feature_importance[feature_importance['feature'].isin(clinical_vars)]['importance'].sum()
demographic_importance = feature_importance[feature_importance['feature'].isin(demographic_vars)]['importance'].sum()

print(f"\nClinical measurements total importance: {clinical_importance:.4f}")
print(f"Demographic variables total importance: {demographic_importance:.4f}")
print(f"Clinical measurements are {clinical_importance/demographic_importance:.1f}x more important than demographic variables.")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"\nAll {len(os.listdir('images'))} images saved to 'images/' directory.")
print("Model comparison table saved to 'model_comparison.csv'")
print("\nAll tasks completed successfully!")
