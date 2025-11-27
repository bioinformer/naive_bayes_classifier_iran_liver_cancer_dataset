# iran_nb_analysis.py
# Python 3 script — Naive Bayes classification workflow for iranliver dataset
# Requirements: pandas, numpy, matplotlib, seaborn, scikit-learn (for confusion matrix display)
# Install with: pip install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

# -----------------------
# 1) Raw numeric data (from Table1 & Table2 screenshots)
# -----------------------
provinces = ["South khorasan","Razavi khorasan","Tehran","Markazi","Sistan","Qom","Ghazvin","Khozestan",
             "Ilam","Bushehr","Golestan","Mazandaran","North khorasan","Chaharmahal","Isfahan",
             "Kohgilouye","Hormozgan","Fars","Ardebil","East azarbaijan","West azarbaijan"]

coverage = [41.40,143.74,155.63,69.60,18.44,53.90,66.30,101.19,39.40,25.00,50.80,338.45,34.80,
            37.00,106.98,25.10,19.00,127.65,63.00,123.60,69.00]

asr_before = [0.47,1.57,2.23,0.32,0.63,0.48,0.32,5.09,0.78,0.82,0.66,1.43,0.86,1.01,0.93,
              1.54,0.51,2.21,2.20,0.97,0.53]

asr_after = [0.47,0.64,2.12,0.66,1.90,1.05,0.67,4.47,2.23,3.16,1.14,0.80,1.89,1.62,0.52,
             2.51,2.23,1.56,2.65,0.61,0.84]

df = pd.DataFrame({
    "Province": provinces,
    "Coverage": coverage,
    "ASR_before": asr_before,
    "ASR_after": asr_after
})

# -----------------------
# 2) Binning functions (based on the graph legends in screenshots)
# -----------------------
def bin_graph1(x):
    # Graph1 legend — 6 grayscale classes (we map to these bins)
    # not included / 0-50 / 50-75 / 75-125 / 125-150 / >150
    if x < 50: return "0-50"
    if x < 75: return "50-75"
    if x < 125: return "75-125"
    if x < 150: return "125-150"
    return ">150"

def bin_graph2(x):
    # Graph2 legend — 5 blue bins: 1-2, 2-3, 3-4, 4-5 (values <1 grouped as 0-1)
    if x < 1: return "0-1"
    if x < 2: return "1-2"
    if x < 3: return "2-3"
    if x < 4: return "3-4"
    return "4-5"

def bin_graph3(x):
    # Graph3 legend — 4 bins: 0.5-2, 2-3, 3-4, 4-4.5 (we map <=2 as 0.5-2 etc.)
    if x < 0.5: return "<0.5"
    if x <= 2: return "0.5-2"
    if x <= 3: return "2-3"
    if x <= 4: return "3-4"
    return "4-4.5"

df["Class_G1"] = df["Coverage"].apply(bin_graph1)
df["Class_G2"] = df["ASR_before"].apply(bin_graph2)
df["Class_G3"] = df["ASR_after"].apply(bin_graph3)

# Save constructed dataset for inspection
df.to_csv("iran_naive_bayes_dataset.csv", index=False)
print("Dataset saved to iran_naive_bayes_dataset.csv")
print(df)

# -----------------------
# 3) Helpers for counts and conditional probability estimation
# -----------------------
def class_counts(df, target):
    return df[target].value_counts().to_dict()

def feature_value_set(df, feature):
    return sorted(df[feature].unique())

def joint_counts(df, target, features):
    cls_counts = class_counts(df, target)
    joint = {f: {cls: Counter() for cls in cls_counts} for f in features}
    for _, row in df.iterrows():
        cls = row[target]
        for f in features:
            joint[f][cls][row[f]] += 1
    return joint

def compute_original_cond(joint, cls_counts, feature_values):
    cond = {f: {cls: {} for cls in cls_counts} for f in joint}
    for f in joint:
        for cls in cls_counts:
            N_cls = cls_counts[cls]
            for v in feature_values[f]:
                n = joint[f][cls].get(v, 0)
                cond[f][cls][v] = (n / N_cls) if N_cls>0 else 0.0
    return cond

def compute_laplace_cond(joint, cls_counts, feature_values):
    cond = {f: {cls: {} for cls in cls_counts} for f in joint}
    for f in joint:
        kf = len(feature_values[f])
        for cls in cls_counts:
            N_cls = cls_counts[cls]
            for v in feature_values[f]:
                n = joint[f][cls].get(v, 0)
                cond[f][cls][v] = (n + 1) / (N_cls + kf)
    return cond

def compute_m_estimate_cond(joint, cls_counts, feature_values, m, p):
    # p here is the prior used (per your instruction this might be 1/num_classes or uniform)
    cond = {f: {cls: {} for cls in cls_counts} for f in joint}
    for f in joint:
        for cls in cls_counts:
            N_cls = cls_counts[cls]
            for v in feature_values[f]:
                n = joint[f][cls].get(v, 0)
                cond[f][cls][v] = (n + m * p) / (N_cls + m)
    return cond

# -----------------------
# 4) Compute counts and conditional tables (target = Class_G1; features = Class_G2, Class_G3)
# -----------------------
target = "Class_G1"
features = ["Class_G2", "Class_G3"]

cls_counts = class_counts(df, target)
feature_values = {f: feature_value_set(df, f) for f in features}
joint = joint_counts(df, target, features)

print("\nTarget class counts (Class_G1):")
print(cls_counts)
print("\nFeature values per feature:")
print(feature_values)

# Original
orig_cond = compute_original_cond(joint, cls_counts, feature_values)

# Laplace (add-1)
laplace_cond = compute_laplace_cond(joint, cls_counts, feature_values)

# m-estimate Variant A: m=3, p = 1 / K where K = number of target classes
K = len(cls_counts)
mA = 3
pA = 1.0 / K
mA_cond = compute_m_estimate_cond(joint, cls_counts, feature_values, mA, pA)

# m-estimate Variant B: m=5, p = uniform over feature values for that feature
mB = 5
mB_cond = {f: {cls: {} for cls in cls_counts} for f in features}
for f in features:
    kf = len(feature_values[f])
    p_uniform = 1.0 / kf
    for cls in cls_counts:
        N_cls = cls_counts[cls]
        for v in feature_values[f]:
            n = joint[f][cls].get(v, 0)
            mB_cond[f][cls][v] = (n + mB * p_uniform) / (N_cls + mB)

# -----------------------
# 5) Posterior computation and MAP prediction helper
# -----------------------
def compute_posteriors(row, cls_counts, cond_tables, features):
    N = sum(cls_counts.values())
    priors = {cls: cls_counts[cls] / N for cls in cls_counts}
    posts = {}
    for cls in cls_counts:
        like = 1.0
        for f in features:
            val = row[f]
            like *= cond_tables[f][cls].get(val, 0.0)
        posts[cls] = priors[cls] * like
    # normalize
    s = sum(posts.values())
    if s > 0:
        for c in posts:
            posts[c] = posts[c] / s
    else:
        # avoid division by zero: return zeros
        for c in posts:
            posts[c] = 0.0
    return posts

def predict_dataset(df, cls_counts, cond_tables, features, target="Class_G1"):
    records = []
    for _, row in df.iterrows():
        posts = compute_posteriors(row, cls_counts, cond_tables, features)
        pred = max(posts, key=posts.get)
        records.append({"Province": row["Province"], "True": row[target], "Pred": pred, "Posteriors": posts})
    return pd.DataFrame(records)

# Get predictions for all models
pred_orig = predict_dataset(df, cls_counts, orig_cond, features, target)
pred_laplace = predict_dataset(df, cls_counts, laplace_cond, features, target)
pred_mA = predict_dataset(df, cls_counts, mA_cond, features, target)
pred_mB = predict_dataset(df, cls_counts, mB_cond, features, target)

# -----------------------
# 6) Evaluate and display results
# -----------------------
def summarize_predictions(df_pred, label):
    acc = accuracy_score(df_pred["True"], df_pred["Pred"])
    cm = confusion_matrix(df_pred["True"], df_pred["Pred"], labels=list(cls_counts.keys()))
    print(f"\n--- {label} ---")
    print("Accuracy: {:.3f}".format(acc))
    print("Confusion matrix (rows=true, cols=pred, class order = {})".format(list(cls_counts.keys())))
    print(cm)
    return acc, cm

acc_o, cm_o = summarize_predictions(pred_orig, "Original (frequency)")
acc_l, cm_l = summarize_predictions(pred_laplace, "Laplace (add-1)")
acc_mA, cm_mA = summarize_predictions(pred_mA, "m-estimate m=3 p=1/K_classes")
acc_mB, cm_mB = summarize_predictions(pred_mB, "m-estimate m=5 p=uniform_feature_vals")

# Save predictions
pred_orig.to_csv("predictions_original.csv", index=False)
pred_laplace.to_csv("predictions_laplace.csv", index=False)
pred_mA.to_csv("predictions_m3_p1k.csv", index=False)
pred_mB.to_csv("predictions_m5_uniform.csv", index=False)
print("\nPredictions saved to CSV files.")

# -----------------------
# 7) Visualizations (simple)
# -----------------------
# Plot prior distribution of classes
labels = list(cls_counts.keys())
counts = [cls_counts[l] for l in labels]
plt.figure(figsize=(8,4))
sns.barplot(x=labels, y=counts)
plt.title("Class prior counts (Class_G1)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("class_priors.png")
print("Saved class_priors.png")

# Show confusion matrix heatmap for Laplace as example
plt.figure(figsize=(8,6))
sns.heatmap(cm_l, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion matrix (Laplace)")
plt.tight_layout()
plt.savefig("confusion_laplace.png")
print("Saved confusion_laplace.png")

print("\nAll done. Review the CSVs and PNGs for detailed outputs.")
