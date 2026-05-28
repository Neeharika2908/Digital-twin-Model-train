import pandas as pd
import numpy as np
import sys

from dynamic_iforest import DynamicIsolationForest


# =========================================
# LOAD DATASET
# =========================================

print("Loading dataset...")
df = pd.read_csv("datasets/UNSW_NB15_cleaned.csv")

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}\n")

# =========================================
# ANALYZE LABEL DISTRIBUTION
# =========================================

print("Label Distribution (Full Dataset):")
print("=" * 50)
print(df['label'].value_counts())
print(f"\nPercentage: ")
print(df['label'].value_counts(normalize=True) * 100)
print("=" * 50 + "\n")

# =========================================
# KEEP ONLY NUMERIC FEATURES
# =========================================

labels = df['label'] if 'label' in df.columns else None

X = df.drop(columns=['label']) if 'label' in df.columns else df

X = X.select_dtypes(include=['number'])

print(f"Features shape: {X.shape}")
print(f"Feature columns: {X.columns.tolist()}\n")

# =========================================
# CREATE LABELS
# =========================================

# IMPORTANT:
# Isolation Forest is unsupervised,
# but evaluation still needs labels.

# Here:
# 0 = normal
# 1 = attack

if labels is not None:
    y = labels.values
    X = X.values
else:
    # Dummy labels (temporary)
    y = np.zeros(len(df))
    X = X.values


# =========================================
# CONVERT TO NUMPY
# =========================================

X = np.array(X, dtype=np.float32)

print(f"Data prepared. Total samples: {len(X)}")
print(f"Data type: {X.dtype}\n")

# =========================================
# SAMPLE AND SHUFFLE DATA
# =========================================

# Sample if too large and shuffle to get proper distribution
if len(X) > 5000:
    print("Dataset is large. Using stratified sampling of 5000 samples...\n")
    
    # Get indices for normal and attack samples
    normal_indices = np.where(y == 0)[0]
    attack_indices = np.where(y == 1)[0]
    
    print(f"Normal samples available: {len(normal_indices)}")
    print(f"Attack samples available: {len(attack_indices)}\n")
    
    # Stratified sampling - keep proportions
    # Take 50% of normal samples and proportional attacks
    n_normal_samples = min(1500, len(normal_indices))
    n_attack_samples = min(3500, len(attack_indices))
    
    # Randomly select indices
    selected_normal = np.random.choice(normal_indices, n_normal_samples, replace=False)
    selected_attack = np.random.choice(attack_indices, n_attack_samples, replace=False)
    
    # Combine and shuffle
    selected_indices = np.concatenate([selected_normal, selected_attack])
    np.random.shuffle(selected_indices)
    
    X = X[selected_indices]
    y = y[selected_indices]
    
    print(f"\nAfter Stratified Sampling (5000 total):")
    print("=" * 50)
    unique, counts = np.unique(y, return_counts=True)
    for label_val, count in zip(unique, counts):
        percentage = (count / len(y)) * 100
        label_name = "Normal" if label_val == 0 else "Attack"
        print(f"{label_name}: {count} samples ({percentage:.2f}%)")
    print("=" * 50 + "\n")

# =========================================
# INITIALIZE DYNAMIC IFOREST
# =========================================

print("Initializing Dynamic Isolation Forest Model...")
print("=" * 60)
print("Hyperparameters:")
print("  - Window Size: 500")
print("  - N Estimators: 100")
print("  - Contamination: 0.25  # Expect ~25% anomalies (will use as percentile)")
print("  - K (Legacy): 1.0  # Not used with percentile method")
print("  - Retrain Interval: 50")
print("\nThreshold Method: Percentile-based")
print("(Uses the contamination parameter as percentile directly)")
print("=" * 60 + "\n")

dif = DynamicIsolationForest(
    window_size=500,
    n_estimators=100,
    k=1.0,  # Legacy parameter, not used with percentile
    contamination=0.25,  # Use 25% as anomaly percentile
    retrain_interval=50
)


# =========================================
# RUN DETECTION
# =========================================

print("Starting Dynamic Detection...\n")

dif.predict_batch(X, labels=y)


# =========================================
# EVALUATE
# =========================================

print("\nEvaluating model...\n")

dif.evaluate()


# =========================================
# SAVE RESULTS
# =========================================

results_df = dif.get_results_df()

results_df.to_csv(
    "logs/unsw_dynamic_results.csv",
    index=False
)

print("\nResults saved successfully to: logs/unsw_dynamic_results.csv")
print(f"Total predictions: {len(results_df)}")
print(f"Anomalies detected: {(results_df['prediction'] == 1).sum()}")

print("\nFirst 5 Results:")
print(results_df.head())