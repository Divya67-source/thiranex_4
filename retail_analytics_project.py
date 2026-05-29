"""
================================================================================
RETAIL ANALYTICS & CUSTOMER CHURN PREDICTION PROJECT
================================================================================
A comprehensive data science project analyzing customer behavior and predicting
churn in a retail environment.

Domain: RETAIL
Objective: Analyze sales trends, customer behavior, and predict customer churn

Author: Data Science Team
Date: 2026
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler
from faker import Faker
import joblib
import pickle
import warnings
import os
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ===============================================================================
# CONFIGURATION & SETUP
# ===============================================================================

print("\n" + "="*80)
print("RETAIL ANALYTICS & CUSTOMER CHURN PREDICTION PROJECT".center(80))
print("="*80 + "\n")

# Create output directory
OUTPUT_DIR = "retail_project_outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Set random seed for reproducibility
np.random.seed(42)
Faker.seed(42)

# ===============================================================================
# SECTION 1: DATA GENERATION
# ===============================================================================

print("\n[SECTION 1] GENERATING SYNTHETIC RETAIL DATASET...")
print("-" * 80)

def generate_retail_dataset(n_records=2000):
    """
    Generate a realistic synthetic retail dataset with customer and transaction data.
    
    Parameters:
    -----------
    n_records : int
        Number of customer records to generate
    
    Returns:
    --------
    pd.DataFrame : Dataset with customer and behavioral features
    """
    fake = Faker()
    
    data = {
        'Customer_ID': [f'CUST_{str(i).zfill(5)}' for i in range(1, n_records + 1)],
        'Age': np.random.randint(18, 80, n_records),
        'Gender': np.random.choice(['Male', 'Female', 'Other'], n_records),
        'Annual_Income': np.random.normal(65000, 25000, n_records).astype(int),
        'Customer_Tenure_Years': np.random.randint(0, 20, n_records),
        'Total_Purchases': np.random.randint(1, 100, n_records),
        'Total_Spending': np.random.normal(15000, 8000, n_records).astype(float),
        'Average_Order_Value': np.random.normal(150, 50, n_records).astype(float),
        'Days_Since_Last_Purchase': np.random.randint(0, 365, n_records),
        'Support_Tickets': np.random.randint(0, 20, n_records),
        'Product_Category_Preference': np.random.choice(['Electronics', 'Apparel', 'Home', 'Sports'], n_records),
        'Membership_Tier': np.random.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], n_records),
        'Has_Loyalty_Card': np.random.choice([0, 1], n_records, p=[0.4, 0.6]),
        'Newsletter_Subscriber': np.random.choice([0, 1], n_records, p=[0.3, 0.7]),
        'Returns_Rate': np.random.uniform(0, 0.5, n_records),
        'Monthly_Spend_Variability': np.random.uniform(0, 1, n_records),
        'Website_Visits_Per_Month': np.random.randint(0, 50, n_records),
        'Cart_Abandonment_Rate': np.random.uniform(0, 1, n_records),
        'Customer_Satisfaction_Score': np.random.uniform(1, 5, n_records),
        'Churn': np.random.choice([0, 1], n_records, p=[0.8, 0.2])  # 20% churn rate
    }
    
    # Create correlation between features and churn
    for idx in range(n_records):
        if data['Days_Since_Last_Purchase'][idx] > 180:
            data['Churn'][idx] = 1 if np.random.random() > 0.3 else 0
        if data['Customer_Satisfaction_Score'][idx] < 2.5:
            data['Churn'][idx] = 1 if np.random.random() > 0.5 else 0
        if data['Support_Tickets'][idx] > 10:
            data['Churn'][idx] = 1 if np.random.random() > 0.6 else 0
    
    df = pd.DataFrame(data)
    return df

# Generate dataset
df_raw = generate_retail_dataset(n_records=2000)

print(f"✓ Dataset generated with {df_raw.shape[0]} records and {df_raw.shape[1]} features")
print(f"\nDataset Shape: {df_raw.shape}")
print(f"\nFirst 5 rows:")
print(df_raw.head())
print(f"\nLast 5 rows:")
print(df_raw.tail())
print(f"\nData Types:")
print(df_raw.dtypes)
print(f"\nBasic Statistics:")
print(df_raw.describe())

# ===============================================================================
# SECTION 2: DATA CLEANING & PREPROCESSING
# ===============================================================================

print("\n\n[SECTION 2] DATA CLEANING & PREPROCESSING...")
print("-" * 80)

df_cleaned = df_raw.copy()

# Check for missing values
print(f"Missing values before cleaning:")
print(df_cleaned.isnull().sum())

# Handle outliers using IQR method
def remove_outliers_iqr(data, columns):
    """Remove outliers using Interquartile Range (IQR) method."""
    df = data.copy()
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cap outliers instead of removing them
        df[col] = df[col].clip(lower_bound, upper_bound)
    return df

numerical_cols = ['Age', 'Annual_Income', 'Total_Purchases', 'Total_Spending', 
                  'Average_Order_Value', 'Days_Since_Last_Purchase', 'Customer_Tenure_Years']

df_cleaned = remove_outliers_iqr(df_cleaned, numerical_cols)
print(f"\n✓ Outliers handled using IQR method")

# Remove duplicate records
initial_rows = len(df_cleaned)
df_cleaned = df_cleaned.drop_duplicates(subset=['Customer_ID'])
print(f"✓ Duplicates removed: {initial_rows - len(df_cleaned)} rows removed")

# Ensure positive values
df_cleaned['Annual_Income'] = df_cleaned['Annual_Income'].clip(lower=20000)
df_cleaned['Total_Spending'] = df_cleaned['Total_Spending'].clip(lower=0)
df_cleaned['Average_Order_Value'] = df_cleaned['Average_Order_Value'].clip(lower=10)

print(f"✓ Data validation completed")
print(f"✓ Cleaned dataset shape: {df_cleaned.shape}")

# Save cleaned dataset
cleaned_file = os.path.join(OUTPUT_DIR, 'cleaned_retail_dataset.csv')
df_cleaned.to_csv(cleaned_file, index=False)
print(f"✓ Cleaned dataset saved: {cleaned_file}")

# ===============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ===============================================================================

print("\n\n[SECTION 3] EXPLORATORY DATA ANALYSIS (EDA)...")
print("-" * 80)

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 12)

# Create a comprehensive EDA figure
fig = plt.figure(figsize=(20, 14))

# 1. Age Distribution
ax1 = plt.subplot(3, 3, 1)
plt.hist(df_cleaned['Age'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
plt.xlabel('Age', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Age Distribution', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

# 2. Income Distribution
ax2 = plt.subplot(3, 3, 2)
plt.hist(df_cleaned['Annual_Income'], bins=30, color='coral', edgecolor='black', alpha=0.7)
plt.xlabel('Annual Income ($)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Annual Income Distribution', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

# 3. Churn Distribution (Pie Chart)
ax3 = plt.subplot(3, 3, 3)
churn_counts = df_cleaned['Churn'].value_counts()
colors = ['#2ecc71', '#e74c3c']
plt.pie(churn_counts, labels=['Retained', 'Churned'], autopct='%1.1f%%', 
        colors=colors, startangle=90, textprops={'fontsize': 10})
plt.title('Customer Churn Distribution', fontsize=12, fontweight='bold')

# 4. Membership Tier vs Churn
ax4 = plt.subplot(3, 3, 4)
churn_by_tier = pd.crosstab(df_cleaned['Membership_Tier'], df_cleaned['Churn'], normalize='index')
churn_by_tier.plot(kind='bar', ax=ax4, color=['#2ecc71', '#e74c3c'], alpha=0.8)
plt.xlabel('Membership Tier', fontsize=10)
plt.ylabel('Proportion', fontsize=10)
plt.title('Churn Rate by Membership Tier', fontsize=12, fontweight='bold')
plt.xticks(rotation=45)
plt.legend(['Retained', 'Churned'], loc='upper right')
plt.grid(axis='y', alpha=0.3)

# 5. Satisfaction Score Distribution
ax5 = plt.subplot(3, 3, 5)
plt.hist(df_cleaned['Customer_Satisfaction_Score'], bins=25, color='purple', 
         edgecolor='black', alpha=0.7)
plt.xlabel('Satisfaction Score', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Customer Satisfaction Distribution', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

# 6. Total Spending vs Customer Tenure
ax6 = plt.subplot(3, 3, 6)
scatter = plt.scatter(df_cleaned['Customer_Tenure_Years'], df_cleaned['Total_Spending'], 
                      c=df_cleaned['Churn'], cmap='RdYlGn_r', alpha=0.6, s=50)
plt.xlabel('Customer Tenure (Years)', fontsize=10)
plt.ylabel('Total Spending ($)', fontsize=10)
plt.title('Spending vs Tenure (colored by Churn)', fontsize=12, fontweight='bold')
plt.colorbar(scatter, label='Churn (0=No, 1=Yes)')
plt.grid(alpha=0.3)

# 7. Days Since Last Purchase vs Churn
ax7 = plt.subplot(3, 3, 7)
days_churn = df_cleaned.groupby('Days_Since_Last_Purchase')['Churn'].mean()
plt.plot(days_churn.index, days_churn.values, marker='o', linewidth=2, 
         markersize=5, color='darkblue')
plt.xlabel('Days Since Last Purchase', fontsize=10)
plt.ylabel('Churn Rate', fontsize=10)
plt.title('Churn Rate by Days Since Last Purchase', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# 8. Product Category Preference
ax8 = plt.subplot(3, 3, 8)
category_counts = df_cleaned['Product_Category_Preference'].value_counts()
plt.bar(category_counts.index, category_counts.values, color='teal', alpha=0.7, edgecolor='black')
plt.xlabel('Product Category', fontsize=10)
plt.ylabel('Number of Customers', fontsize=10)
plt.title('Customer Distribution by Product Category', fontsize=12, fontweight='bold')
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)

# 9. Correlation Heatmap
ax9 = plt.subplot(3, 3, 9)
numerical_features = ['Age', 'Annual_Income', 'Customer_Tenure_Years', 'Total_Purchases',
                      'Total_Spending', 'Average_Order_Value', 'Days_Since_Last_Purchase',
                      'Support_Tickets', 'Customer_Satisfaction_Score', 'Churn']
corr_matrix = df_cleaned[numerical_features].corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0, ax=ax9, 
            cbar_kws={'label': 'Correlation'}, square=True)
plt.title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')

plt.tight_layout()
eda_file = os.path.join(OUTPUT_DIR, 'eda_visualizations.png')
plt.savefig(eda_file, dpi=300, bbox_inches='tight')
print(f"✓ EDA visualizations saved: {eda_file}")
plt.close()

# Additional detailed visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Box plot for satisfaction by churn
sns.boxplot(data=df_cleaned, x='Churn', y='Customer_Satisfaction_Score', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Satisfaction Score by Churn Status', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Churn (0=No, 1=Yes)')

# Violin plot for total spending by membership
sns.violinplot(data=df_cleaned, x='Membership_Tier', y='Total_Spending', ax=axes[0, 1], palette='Set1')
axes[0, 1].set_title('Spending Distribution by Membership Tier', fontsize=12, fontweight='bold')
axes[0, 1].tick_params(axis='x', rotation=45)

# Count plot for loyalty card vs churn
loyalty_churn = pd.crosstab(df_cleaned['Has_Loyalty_Card'], df_cleaned['Churn'])
loyalty_churn.plot(kind='bar', ax=axes[1, 0], color=['#2ecc71', '#e74c3c'], alpha=0.8)
axes[1, 0].set_title('Churn by Loyalty Card Status', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Customer Count')
axes[1, 0].set_xlabel('Has Loyalty Card (0=No, 1=Yes)')
axes[1, 0].legend(['Retained', 'Churned'])

# Returns rate distribution
axes[1, 1].hist(df_cleaned['Returns_Rate'], bins=30, color='orange', alpha=0.7, edgecolor='black')
axes[1, 1].set_title('Returns Rate Distribution', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Returns Rate')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
eda_file2 = os.path.join(OUTPUT_DIR, 'eda_detailed_visualizations.png')
plt.savefig(eda_file2, dpi=300, bbox_inches='tight')
print(f"✓ Additional EDA visualizations saved: {eda_file2}")
plt.close()

print(f"✓ EDA completed successfully")

# ===============================================================================
# SECTION 4: STATISTICAL ANALYSIS
# ===============================================================================

print("\n\n[SECTION 4] STATISTICAL ANALYSIS...")
print("-" * 80)

stats_report = []

# Summary statistics
stats_report.append("\n=== SUMMARY STATISTICS ===\n")
stats_report.append(f"Total Customers: {len(df_cleaned)}")
stats_report.append(f"Churned Customers: {df_cleaned['Churn'].sum()} ({df_cleaned['Churn'].mean()*100:.2f}%)")
stats_report.append(f"Retained Customers: {(1-df_cleaned['Churn']).sum()} ({(1-df_cleaned['Churn']).mean()*100:.2f}%)")

# Age statistics
stats_report.append("\n=== AGE STATISTICS ===")
stats_report.append(f"Mean Age: {df_cleaned['Age'].mean():.2f} years")
stats_report.append(f"Median Age: {df_cleaned['Age'].median():.2f} years")
stats_report.append(f"Std Dev Age: {df_cleaned['Age'].std():.2f} years")

# Income statistics
stats_report.append("\n=== INCOME STATISTICS ===")
stats_report.append(f"Mean Annual Income: ${df_cleaned['Annual_Income'].mean():.2f}")
stats_report.append(f"Median Annual Income: ${df_cleaned['Annual_Income'].median():.2f}")
stats_report.append(f"Std Dev Income: ${df_cleaned['Annual_Income'].std():.2f}")

# Spending statistics
stats_report.append("\n=== SPENDING STATISTICS ===")
stats_report.append(f"Mean Total Spending: ${df_cleaned['Total_Spending'].mean():.2f}")
stats_report.append(f"Median Total Spending: ${df_cleaned['Total_Spending'].median():.2f}")
stats_report.append(f"Std Dev Spending: ${df_cleaned['Total_Spending'].std():.2f}")

# Churn analysis
stats_report.append("\n=== CHURN ANALYSIS BY KEY FACTORS ===")
churn_by_membership = df_cleaned.groupby('Membership_Tier')['Churn'].agg(['sum', 'count', 'mean'])
stats_report.append("\nChurn by Membership Tier:")
for tier in churn_by_membership.index:
    rate = churn_by_membership.loc[tier, 'mean'] * 100
    stats_report.append(f"  {tier}: {churn_by_membership.loc[tier, 'sum']:.0f}/{churn_by_membership.loc[tier, 'count']:.0f} ({rate:.2f}%)")

# Correlation analysis
stats_report.append("\n=== CORRELATION ANALYSIS ===")
stats_report.append("Top 10 features correlated with Churn:")
churn_corr = df_cleaned[numerical_features].corr()['Churn'].sort_values(ascending=False)
for i, (feature, corr_value) in enumerate(churn_corr.items(), 1):
    if feature != 'Churn':
        stats_report.append(f"  {i}. {feature}: {corr_value:.4f}")

# Days since purchase analysis
stats_report.append("\n=== CUSTOMER ENGAGEMENT METRICS ===")
stats_report.append(f"Mean Days Since Last Purchase: {df_cleaned['Days_Since_Last_Purchase'].mean():.2f} days")
stats_report.append(f"Mean Website Visits/Month: {df_cleaned['Website_Visits_Per_Month'].mean():.2f}")
stats_report.append(f"Mean Customer Satisfaction: {df_cleaned['Customer_Satisfaction_Score'].mean():.2f}/5.0")
stats_report.append(f"Newsletter Subscribers: {df_cleaned['Newsletter_Subscriber'].sum()} ({df_cleaned['Newsletter_Subscriber'].mean()*100:.2f}%)")

# Print statistics
stats_text = "\n".join(stats_report)
print(stats_text)

# ===============================================================================
# SECTION 5: FEATURE ENGINEERING & PREPROCESSING FOR MODELING
# ===============================================================================

print("\n\n[SECTION 5] FEATURE ENGINEERING & MODEL PREPARATION...")
print("-" * 80)

df_model = df_cleaned.copy()

# Encode categorical variables
label_encoders = {}
categorical_features = ['Gender', 'Product_Category_Preference', 'Membership_Tier']

for feature in categorical_features:
    le = LabelEncoder()
    df_model[feature] = le.fit_transform(df_model[feature])
    label_encoders[feature] = le

# Drop Customer_ID as it's not a feature
df_model = df_model.drop('Customer_ID', axis=1)

# Separate features and target
X = df_model.drop('Churn', axis=1)
y = df_model['Churn']

print(f"✓ Features prepared: {X.shape[1]} features, {X.shape[0]} samples")
print(f"✓ Target variable (Churn): Class distribution - {y.value_counts().to_dict()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✓ Train-test split: {X_train.shape[0]} training, {X_test.shape[0]} testing")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
scaler_file = os.path.join(OUTPUT_DIR, 'feature_scaler.pkl')
joblib.dump(scaler, scaler_file)
print(f"✓ Feature scaler saved: {scaler_file}")

# ===============================================================================
# SECTION 6: PREDICTIVE MODELING - CHURN PREDICTION
# ===============================================================================

print("\n\n[SECTION 6] BUILDING PREDICTIVE MODELS - CHURN PREDICTION...")
print("-" * 80)

# Model 1: Logistic Regression
print("\nTraining Model 1: Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_precision = precision_score(y_test, y_pred_lr)
lr_recall = recall_score(y_test, y_pred_lr)
lr_f1 = f1_score(y_test, y_pred_lr)

print(f"  Accuracy: {lr_accuracy:.4f}")
print(f"  Precision: {lr_precision:.4f}")
print(f"  Recall: {lr_recall:.4f}")
print(f"  F1-Score: {lr_f1:.4f}")

# Model 2: Random Forest Classifier
print("\nTraining Model 2: Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=15)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)

print(f"  Accuracy: {rf_accuracy:.4f}")
print(f"  Precision: {rf_precision:.4f}")
print(f"  Recall: {rf_recall:.4f}")
print(f"  F1-Score: {rf_f1:.4f}")

# Select best model
best_model = rf_model if rf_f1 > lr_f1 else lr_model
best_predictions = y_pred_rf if rf_f1 > lr_f1 else y_pred_lr
best_predictions_proba = y_pred_proba_rf if rf_f1 > lr_f1 else y_pred_proba_lr
best_model_name = "Random Forest" if rf_f1 > lr_f1 else "Logistic Regression"

print(f"\n✓ Best Model Selected: {best_model_name} (F1-Score: {max(rf_f1, lr_f1):.4f})")

# Save models
lr_file = os.path.join(OUTPUT_DIR, 'logistic_regression_model.pkl')
rf_file = os.path.join(OUTPUT_DIR, 'random_forest_model.pkl')
joblib.dump(lr_model, lr_file)
joblib.dump(rf_model, rf_file)
print(f"✓ Models saved: {lr_file}, {rf_file}")

# ===============================================================================
# SECTION 7: MODEL EVALUATION
# ===============================================================================

print("\n\n[SECTION 7] MODEL EVALUATION & VISUALIZATION...")
print("-" * 80)

# Create evaluation visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 1. Confusion Matrix - Logistic Regression
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], 
            xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])
axes[0, 0].set_title(f'Logistic Regression\nConfusion Matrix', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('True Label')
axes[0, 0].set_xlabel('Predicted Label')

# 2. Confusion Matrix - Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1],
            xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'])
axes[0, 1].set_title(f'Random Forest\nConfusion Matrix', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('True Label')
axes[0, 1].set_xlabel('Predicted Label')

# 3. Model Performance Comparison
models = ['Logistic\nRegression', 'Random\nForest']
accuracies = [lr_accuracy, rf_accuracy]
precisions = [lr_precision, rf_precision]
recalls = [lr_recall, rf_recall]
f1_scores = [lr_f1, rf_f1]

x = np.arange(len(models))
width = 0.2

axes[0, 2].bar(x - 1.5*width, accuracies, width, label='Accuracy', color='skyblue')
axes[0, 2].bar(x - 0.5*width, precisions, width, label='Precision', color='lightcoral')
axes[0, 2].bar(x + 0.5*width, recalls, width, label='Recall', color='lightgreen')
axes[0, 2].bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='plum')

axes[0, 2].set_ylabel('Score', fontsize=11)
axes[0, 2].set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
axes[0, 2].set_xticks(x)
axes[0, 2].set_xticklabels(models)
axes[0, 2].legend(loc='lower right', fontsize=9)
axes[0, 2].set_ylim([0, 1.1])
axes[0, 2].grid(axis='y', alpha=0.3)

# 4. ROC Curve - Logistic Regression
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
roc_auc_lr = auc(fpr_lr, tpr_lr)
axes[1, 0].plot(fpr_lr, tpr_lr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_lr:.3f})')
axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[1, 0].set_xlim([0.0, 1.0])
axes[1, 0].set_ylim([0.0, 1.05])
axes[1, 0].set_xlabel('False Positive Rate', fontsize=11)
axes[1, 0].set_ylabel('True Positive Rate', fontsize=11)
axes[1, 0].set_title('Logistic Regression - ROC Curve', fontsize=12, fontweight='bold')
axes[1, 0].legend(loc="lower right")
axes[1, 0].grid(alpha=0.3)

# 5. ROC Curve - Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)
axes[1, 1].plot(fpr_rf, tpr_rf, color='green', lw=2, label=f'ROC curve (AUC = {roc_auc_rf:.3f})')
axes[1, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
axes[1, 1].set_xlim([0.0, 1.0])
axes[1, 1].set_ylim([0.0, 1.05])
axes[1, 1].set_xlabel('False Positive Rate', fontsize=11)
axes[1, 1].set_ylabel('True Positive Rate', fontsize=11)
axes[1, 1].set_title('Random Forest - ROC Curve', fontsize=12, fontweight='bold')
axes[1, 1].legend(loc="lower right")
axes[1, 1].grid(alpha=0.3)

# 6. Feature Importance - Random Forest
feature_importance = rf_model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=True).tail(15)

axes[1, 2].barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='teal', alpha=0.7)
axes[1, 2].set_xlabel('Importance', fontsize=11)
axes[1, 2].set_title('Random Forest - Top 15 Feature Importance', fontsize=12, fontweight='bold')
axes[1, 2].grid(axis='x', alpha=0.3)

plt.tight_layout()
eval_file = os.path.join(OUTPUT_DIR, 'model_evaluation.png')
plt.savefig(eval_file, dpi=300, bbox_inches='tight')
print(f"✓ Model evaluation visualizations saved: {eval_file}")
plt.close()

# ===============================================================================
# SECTION 8: SALES FORECASTING (BONUS PREDICTIVE MODEL)
# ===============================================================================

print("\n\n[SECTION 8] BONUS: SALES FORECASTING MODEL...")
print("-" * 80)

# Prepare data for sales prediction
X_sales = df_model.drop('Churn', axis=1)
y_sales = df_cleaned['Total_Spending']

X_train_sales, X_test_sales, y_train_sales, y_test_sales = train_test_split(
    X_sales, y_sales, test_size=0.2, random_state=42
)

# Scale sales features
scaler_sales = StandardScaler()
X_train_sales_scaled = scaler_sales.fit_transform(X_train_sales)
X_test_sales_scaled = scaler_sales.transform(X_test_sales)

# Train Random Forest Regressor for sales prediction
print("Training Random Forest Regressor for Sales Prediction...")
rf_sales = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=15)
rf_sales.fit(X_train_sales, y_train_sales)
y_pred_sales = rf_sales.predict(X_test_sales)

# Evaluate
mae_sales = mean_absolute_error(y_test_sales, y_pred_sales)
rmse_sales = np.sqrt(mean_squared_error(y_test_sales, y_pred_sales))
r2_sales = r2_score(y_test_sales, y_pred_sales)

print(f"  MAE: ${mae_sales:.2f}")
print(f"  RMSE: ${rmse_sales:.2f}")
print(f"  R² Score: {r2_sales:.4f}")

# Save sales model
sales_model_file = os.path.join(OUTPUT_DIR, 'sales_prediction_model.pkl')
joblib.dump(rf_sales, sales_model_file)
print(f"✓ Sales prediction model saved: {sales_model_file}")

# Visualize sales prediction
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Actual vs Predicted
axes[0].scatter(y_test_sales, y_pred_sales, alpha=0.5, s=30, color='darkblue')
min_val = min(y_test_sales.min(), y_pred_sales.min())
max_val = max(y_test_sales.max(), y_pred_sales.max())
axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Spending ($)', fontsize=12)
axes[0].set_ylabel('Predicted Spending ($)', fontsize=12)
axes[0].set_title(f'Sales Prediction: Actual vs Predicted (R² = {r2_sales:.4f})', 
                  fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Residuals
residuals = y_test_sales - y_pred_sales
axes[1].scatter(y_pred_sales, residuals, alpha=0.5, s=30, color='darkgreen')
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted Spending ($)', fontsize=12)
axes[1].set_ylabel('Residuals ($)', fontsize=12)
axes[1].set_title('Residual Plot - Sales Prediction', fontsize=12, fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
sales_viz_file = os.path.join(OUTPUT_DIR, 'sales_prediction_analysis.png')
plt.savefig(sales_viz_file, dpi=300, bbox_inches='tight')
print(f"✓ Sales prediction visualization saved: {sales_viz_file}")
plt.close()

# ===============================================================================
# SECTION 9: BUSINESS INSIGHTS & CONCLUSIONS
# ===============================================================================

print("\n\n[SECTION 9] BUSINESS INSIGHTS & CONCLUSIONS...")
print("-" * 80)

insights = []
insights.append("\n" + "="*80)
insights.append("RETAIL ANALYTICS - BUSINESS INSIGHTS & RECOMMENDATIONS".center(80))
insights.append("="*80 + "\n")

insights.append("1. CHURN ANALYSIS")
insights.append("-" * 80)
churn_rate = (df_cleaned['Churn'].sum() / len(df_cleaned)) * 100
insights.append(f"   • Current churn rate: {churn_rate:.2f}%")
insights.append(f"   • Number of at-risk customers: {df_cleaned['Churn'].sum()}")
insights.append(f"   • Churn prediction model accuracy: {max(lr_accuracy, rf_accuracy):.2f}%")

insights.append("\n2. KEY CHURN DRIVERS")
insights.append("-" * 80)
top_corr = churn_corr[1:6]  # Top 5 correlated features (excluding Churn itself)
for i, (feature, corr_value) in enumerate(top_corr.items(), 1):
    direction = "negative" if corr_value < 0 else "positive"
    insights.append(f"   {i}. {feature}: {direction} correlation ({abs(corr_value):.4f})")

insights.append("\n3. CUSTOMER SATISFACTION INSIGHTS")
insights.append("-" * 80)
low_satisfaction = df_cleaned[df_cleaned['Customer_Satisfaction_Score'] < 2.5]
low_satisfaction_churn = (low_satisfaction['Churn'].sum() / len(low_satisfaction)) * 100
insights.append(f"   • Customers with low satisfaction (<2.5): {len(low_satisfaction)}")
insights.append(f"   • Churn rate for low satisfaction customers: {low_satisfaction_churn:.2f}%")
insights.append(f"   • Average satisfaction score: {df_cleaned['Customer_Satisfaction_Score'].mean():.2f}/5.0")
insights.append(f"   → ACTION: Implement satisfaction improvement programs")

insights.append("\n4. MEMBERSHIP TIER ANALYSIS")
insights.append("-" * 80)
for tier in ['Platinum', 'Gold', 'Silver', 'Bronze']:
    tier_data = df_cleaned[df_cleaned['Membership_Tier'] == tier]
    tier_churn = (tier_data['Churn'].sum() / len(tier_data)) * 100
    insights.append(f"   • {tier}: {len(tier_data)} customers, Churn rate: {tier_churn:.2f}%")
insights.append(f"   → ACTION: Upgrade loyalty programs for lower tiers")

insights.append("\n5. ENGAGEMENT METRICS")
insights.append("-" * 80)
high_days_since_purchase = df_cleaned[df_cleaned['Days_Since_Last_Purchase'] > 180]
high_days_churn = (high_days_since_purchase['Churn'].sum() / len(high_days_since_purchase)) * 100
insights.append(f"   • Customers inactive for >180 days: {len(high_days_since_purchase)}")
insights.append(f"   • Churn rate for inactive customers: {high_days_churn:.2f}%")
insights.append(f"   • Average days since last purchase: {df_cleaned['Days_Since_Last_Purchase'].mean():.2f}")
insights.append(f"   → ACTION: Implement re-engagement campaigns for inactive customers")

insights.append("\n6. LOYALTY & SUBSCRIPTION INSIGHTS")
insights.append("-" * 80)
loyalty_churn = df_cleaned[df_cleaned['Has_Loyalty_Card'] == 1]['Churn'].mean() * 100
no_loyalty_churn = df_cleaned[df_cleaned['Has_Loyalty_Card'] == 0]['Churn'].mean() * 100
insights.append(f"   • Churn rate with loyalty card: {loyalty_churn:.2f}%")
insights.append(f"   • Churn rate without loyalty card: {no_loyalty_churn:.2f}%")
insights.append(f"   • Churn reduction with loyalty: {no_loyalty_churn - loyalty_churn:.2f}%")
insights.append(f"   → ACTION: Promote loyalty card enrollment as churn prevention tool")

insights.append("\n7. SALES PERFORMANCE")
insights.append("-" * 80)
high_spenders = df_cleaned[df_cleaned['Total_Spending'] > df_cleaned['Total_Spending'].quantile(0.75)]
high_spender_churn = (high_spenders['Churn'].sum() / len(high_spenders)) * 100
insights.append(f"   • Top 25% spenders churn rate: {high_spender_churn:.2f}%")
insights.append(f"   • Average spending per customer: ${df_cleaned['Total_Spending'].mean():.2f}")
insights.append(f"   • Revenue at risk (churned customers avg spend): ${df_cleaned[df_cleaned['Churn']==1]['Total_Spending'].mean():.2f}")
insights.append(f"   → ACTION: Implement VIP retention programs for high-value customers")

insights.append("\n8. PREDICTIVE MODEL SUMMARY")
insights.append("-" * 80)
insights.append(f"   • Best performing model: {best_model_name}")
insights.append(f"   • Accuracy: {max(lr_accuracy, rf_accuracy):.2f}%")
insights.append(f"   • Precision: {max(lr_precision, rf_precision):.2f}%")
insights.append(f"   • Recall: {max(lr_recall, rf_recall):.2f}%")
insights.append(f"   • F1-Score: {max(lr_f1, rf_f1):.2f}%")

insights.append("\n9. SALES FORECASTING MODEL")
insights.append("-" * 80)
insights.append(f"   • R² Score: {r2_sales:.4f}")
insights.append(f"   • Mean Absolute Error (MAE): ${mae_sales:.2f}")
insights.append(f"   • Root Mean Squared Error (RMSE): ${rmse_sales:.2f}")

insights.append("\n10. STRATEGIC RECOMMENDATIONS")
insights.append("-" * 80)
insights.append("   1. Implement proactive churn prediction and intervention program")
insights.append("   2. Focus retention efforts on low-satisfaction customers")
insights.append("   3. Re-engage inactive customers with targeted campaigns")
insights.append("   4. Expand loyalty program and incentivize card enrollment")
insights.append("   5. Create VIP customer retention program for high-value segments")
insights.append("   6. Improve customer support to reduce churn drivers")
insights.append("   7. Use predictive models for early warning system")
insights.append("   8. Monitor satisfaction scores and address pain points")

insights.append("\n11. EXPECTED BUSINESS IMPACT")
insights.append("-" * 80)
avg_churn_value = df_cleaned[df_cleaned['Churn']==1]['Total_Spending'].mean()
current_at_risk = (high_days_since_purchase['Churn'].sum() + low_satisfaction['Churn'].sum())
potential_savings = current_at_risk * avg_churn_value * 0.5  # 50% reduction goal

insights.append(f"   • Current annual churn impact: ~${df_cleaned['Churn'].sum() * avg_churn_value:,.0f}")
insights.append(f"   • Potential savings from 50% churn reduction: ${potential_savings:,.0f}")
insights.append(f"   • Customers requiring attention: ~{current_at_risk}")

insights.append("\n" + "="*80 + "\n")

insights_text = "\n".join(insights)
print(insights_text)

# ===============================================================================
# SECTION 10: SAVE REPORTS
# ===============================================================================

print("\n[SECTION 10] SAVING REPORTS & ARTIFACTS...")
print("-" * 80)

# Save statistics report
stats_report_file = os.path.join(OUTPUT_DIR, 'statistical_analysis_report.txt')
with open(stats_report_file, 'w', encoding='utf-8') as f:
    f.write(stats_text)
print(f"✓ Statistical analysis report saved: {stats_report_file}")

# Save insights report
insights_report_file = os.path.join(OUTPUT_DIR, 'business_insights_report.txt')
with open(insights_report_file, 'w', encoding='utf-8') as f:
    f.write(insights_text)
print(f"✓ Business insights report saved: {insights_report_file}")

# Create comprehensive summary report
summary_report = f"""
{'='*80}
RETAIL ANALYTICS PROJECT - COMPREHENSIVE SUMMARY REPORT
{'='*80}

PROJECT OVERVIEW
{'-'*80}
Domain: Retail Analytics & Customer Churn Prediction
Dataset: Synthetic retail customer data
Records Analyzed: {len(df_cleaned)}
Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EXECUTIVE SUMMARY
{'-'*80}
This project analyzed customer behavior patterns in a retail environment to predict
churn and identify key drivers of customer retention. The analysis combined exploratory
data analysis, statistical methods, and machine learning models to provide actionable
business insights.

KEY METRICS
{'-'*80}
Total Customers: {len(df_cleaned)}
Churn Rate: {(df_cleaned['Churn'].sum() / len(df_cleaned)) * 100:.2f}%
Average Customer Spending: ${df_cleaned['Total_Spending'].mean():.2f}
Average Tenure: {df_cleaned['Customer_Tenure_Years'].mean():.2f} years
Average Satisfaction: {df_cleaned['Customer_Satisfaction_Score'].mean():.2f}/5.0

MODEL PERFORMANCE
{'-'*80}
Best Model: {best_model_name}
Accuracy: {max(lr_accuracy, rf_accuracy):.4f}
Precision: {max(lr_precision, rf_precision):.4f}
Recall: {max(lr_recall, rf_recall):.4f}
F1-Score: {max(lr_f1, rf_f1):.4f}
ROC-AUC: {max(roc_auc_lr, roc_auc_rf):.4f}

SALES FORECASTING MODEL
{'-'*80}
R² Score: {r2_sales:.4f}
MAE: ${mae_sales:.2f}
RMSE: ${rmse_sales:.2f}

DELIVERABLES
{'-'*80}
✓ Cleaned Dataset: cleaned_retail_dataset.csv
✓ Churn Prediction Model: random_forest_model.pkl
✓ Sales Prediction Model: sales_prediction_model.pkl
✓ Feature Scaler: feature_scaler.pkl
✓ EDA Visualizations: eda_visualizations.png, eda_detailed_visualizations.png
✓ Model Evaluation: model_evaluation.png
✓ Sales Analysis: sales_prediction_analysis.png
✓ Statistical Report: statistical_analysis_report.txt
✓ Business Insights: business_insights_report.txt

RECOMMENDATIONS
{'-'*80}
1. Deploy churn prediction model for early warning system
2. Implement targeted retention campaigns for high-risk customers
3. Enhance customer support to address satisfaction issues
4. Expand loyalty programs to increase engagement
5. Use sales forecasting model for inventory optimization

{'='*80}
"""

summary_file = os.path.join(OUTPUT_DIR, 'PROJECT_SUMMARY.txt')
with open(summary_file, 'w', encoding='utf-8') as f:
    f.write(summary_report)
print(f"✓ Project summary report saved: {summary_file}")

# ===============================================================================
# FINAL SUMMARY
# ===============================================================================

print("\n" + "="*80)
print("PROJECT COMPLETION SUMMARY".center(80))
print("="*80)

print(f"\n📊 OUTPUT FILES GENERATED:")
print(f"   ✓ {len(os.listdir(OUTPUT_DIR))} files created in '{OUTPUT_DIR}/' directory")

output_files = os.listdir(OUTPUT_DIR)
for i, file in enumerate(sorted(output_files), 1):
    file_path = os.path.join(OUTPUT_DIR, file)
    file_size = os.path.getsize(file_path) / 1024  # Size in KB
    print(f"   {i}. {file} ({file_size:.2f} KB)")

print(f"\n🎯 PROJECT INSIGHTS:")
print(f"   • Churn Prediction Accuracy: {max(lr_accuracy, rf_accuracy)*100:.2f}%")
print(f"   • Sales Forecast R²: {r2_sales:.4f}")
print(f"   • High-Risk Customers Identified: {df_cleaned['Churn'].sum()}")
print(f"   • Revenue at Risk: ${df_cleaned[df_cleaned['Churn']==1]['Total_Spending'].sum():,.2f}")

print(f"\n✅ PROJECT STATUS: COMPLETED SUCCESSFULLY")
print(f"\n📁 All outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")
print("\n" + "="*80 + "\n")
