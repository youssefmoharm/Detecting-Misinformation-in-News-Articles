# pip install pandas numpy seaborn matplotlib

print("Step 3: Extracting linguistic features...\n")

# ✅ REPRODUCIBILITY FIX
import random
import numpy as np

random.seed(42)
np.random.seed(42)

# -----------------------------
# IMPORTS
# -----------------------------
import sys

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# LOAD DATA
# -----------------------------
try:
    df = pd.read_csv("cleaned_data.csv")
    print("Loaded cleaned_data.csv\n")
except Exception as e:
    print("Error loading file:", e)
    sys.exit(1)

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
# The lexicon and feature formulas live in misinfo/features.py so the
# research pipeline and the demo app always compute identical features.
from misinfo.features import FEATURE_NAMES, extract_many

features = extract_many(df['text'].astype(str))

# -----------------------------
# CREATE FEATURE DATAFRAME
# -----------------------------
feature_names = FEATURE_NAMES

features_df = pd.DataFrame(features, columns=feature_names)

# Add label
features_df['label'] = df['label'].values

# -----------------------------
# SAVE FEATURES
# -----------------------------
features_df.to_csv("linguistic_features.csv", index=False)

print("✅ Linguistic features saved as linguistic_features.csv\n")

# -----------------------------
# CORRELATION ANALYSIS
# -----------------------------
print("Feature Correlations with Label:\n")

correlations = features_df.corr()['label'].drop('label')
print(correlations.sort_values(ascending=False))

# -----------------------------
# HEATMAP
# -----------------------------
plt.figure(figsize=(10,6))
sns.heatmap(features_df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

print("\n✅ Step 3 completed ✅")