"""Do an: Mo hinh hoc may phan loai va du doan ung thu vu (WDBC).
Chay: python breast_cancer_prediction.py
Dat file ZIP du lieu cua ban cung thu muc voi file Python nay.
"""
from pathlib import Path
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_score, recall_score, f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# -------------------- 1. DOC DU LIEU --------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_ZIP = BASE_DIR / "breast+cancer+wisconsin+diagnostic.zip"
DATA_FILE = BASE_DIR / "wdbc.data"  # Du phong neu ban giai nen ZIP
OUTPUT = BASE_DIR / "output"
OUTPUT.mkdir(exist_ok=True)

# 10 dac trung, moi dac trung co mean, se va worst => 30 cot
FEATURES = [
    f"{name}_{stat}"
    for stat in ["mean", "se", "worst"]
    for name in [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"
    ]
]
COLUMNS = ["id", "diagnosis"] + FEATURES

if DATA_ZIP.exists():
    with zipfile.ZipFile(DATA_ZIP) as z:
        with z.open("wdbc.data") as data:
            df = pd.read_csv(data, header=None, names=COLUMNS)
elif DATA_FILE.exists():
    df = pd.read_csv(DATA_FILE, header=None, names=COLUMNS)
else:
    raise FileNotFoundError("Khong tim thay file ZIP hoac wdbc.data canh file Python!")

print("\n=== 1. THONG TIN DU LIEU ===")
print("So mau:", len(df), "| So dac trung:", len(FEATURES))
print("Phan bo nhan (M: ac tinh, B: lanh tinh):")
print(df["diagnosis"].value_counts())
print("So gia tri thieu:", int(df.isna().sum().sum()))
print("So ID trung lap:", int(df["id"].duplicated().sum()))
print("5 dong dau:")
print(df.head().to_string(index=False))

# -------------------- 2. CHUAN BI DU LIEU --------------------
# Khong dung ID de du doan. Doi nhan: ac tinh=1, lanh tinh=0.
X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
y = df["diagnosis"].map({"B": 0, "M": 1})
if y.isna().any():
    raise ValueError("Du lieu co nhan khac B/M; can kiem tra lai!")
y = y.astype(int)

# Khong tu dong xoa outlier vi co the la mau benh ly quan trong.
# Chia 80/20, stratify giu ty le 2 nhom; random_state de lap lai ket qua.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("\n=== 2. CHIA DU LIEU ===")
print(f"Train: {len(X_train)} mau | Test: {len(X_test)} mau")

# -------------------- 3. PHAN TICH VA VE BIEU DO EDA --------------------
counts = df["diagnosis"].value_counts().reindex(["B", "M"])
plt.figure(figsize=(6, 4))
plt.bar(["Benign (B)", "Malignant (M)"], counts, color=["#16a085", "#d97757"])
for i, value in enumerate(counts):
    plt.text(i, value + 4, str(value), ha="center")
plt.title("Class distribution - WDBC")
plt.ylabel("Number of samples")
plt.tight_layout()
plt.savefig(OUTPUT / "01_class_distribution.png", dpi=150)
plt.close()

# Ma tran tuong quan cho 10 dac trung mean (de bieu do de doc)
mean_features = [f for f in FEATURES if f.endswith("_mean")]
corr = X[mean_features].corr()
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
fig.colorbar(im, ax=ax)
ax.set_xticks(range(len(mean_features)), labels=mean_features, rotation=55, ha="right")
ax.set_yticks(range(len(mean_features)), labels=mean_features)
plt.title("Correlation of 10 mean features")
plt.tight_layout()
plt.savefig(OUTPUT / "02_correlation.png", dpi=150)
plt.close()

# -------------------- 4. XAY DUNG 4 MO HINH --------------------
# Pipeline giup: chi tinh tham so dien thieu/chuan hoa tren train, tranh data leakage.
# Decision Tree/Random Forest khong can chuan hoa.
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, random_state=42)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", random_state=42)),
    ]),
}

# Cross-validation tren TRAIN (khong dung test de chon mo hinh).
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="recall", n_jobs=1)
    cv_results[name] = float(scores.mean())

# Chon mo hinh theo Recall cua lop ac tinh tren cross-validation.
best_name = max(cv_results, key=cv_results.get)
print("\n=== 3. CROSS-VALIDATION 5-FOLD (RECALL AC TINH) ===")
for name, value in cv_results.items():
    print(f"{name:22s}: {value:.4f}")
print("Mo hinh duoc chon theo CV:", best_name)

# -------------------- 5. HUAN LUYEN VA DANH GIA --------------------
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "CV Recall": cv_results[name],
    })
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malignant"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - " + name)
    plt.tight_layout()
    plt.savefig(OUTPUT / ("cm_" + name.lower().replace(" ", "_") + ".png"), dpi=150)
    plt.close()

res_df = pd.DataFrame(results)
print("\n=== 4. KET QUA TREN TAP TEST (20%) ===")
print(res_df.round(4).to_string(index=False))
res_df.to_csv(OUTPUT / "model_results.csv", index=False, encoding="utf-8-sig")

ax = res_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
    kind="bar", figsize=(10, 5), ylim=(0, 1.08), rot=10
)
ax.set_ylabel("Score")
ax.set_title("Comparison of 4 classification models")
plt.tight_layout()
plt.savefig(OUTPUT / "03_model_comparison.png", dpi=150)
plt.close()

# Do quan trong dac trung cua Random Forest
rf = models["Random Forest"].named_steps["model"]
importance = pd.Series(rf.feature_importances_, index=FEATURES).nlargest(10).sort_values()
plt.figure(figsize=(8, 5))
importance.plot(kind="barh", color="#607d8b")
plt.title("Top 10 important features - Random Forest")
plt.tight_layout()
plt.savefig(OUTPUT / "04_feature_importance.png", dpi=150)
plt.close()

# -------------------- 6. LUU MO HINH VA DU DOAN MAU MOI --------------------
best_model = models[best_name]
joblib.dump({"model": best_model, "features": FEATURES}, OUTPUT / "best_model.joblib")
print("\n=== 5. DU DOAN THU 1 MAU TU TAP TEST ===")
# Demo du doan bang mau THAT trong tap test; khong tu tao gia tri y khoa.
new_patient = X_test.iloc[[0]]
predicted = int(best_model.predict(new_patient)[0])
actual = int(y_test.iloc[0])
label = {0: "Lanh tinh (Benign)", 1: "Ac tinh (Malignant)"}
print("Ket qua du doan:", label[predicted])
print("Nhan thuc te:  ", label[actual])
print("\n=== 6. BAO CAO CHI TIET MO HINH DUOC CHON ===")
print(classification_report(y_test, best_model.predict(X_test), target_names=["Benign", "Malignant"], zero_division=0))
print("Da luu bang ket qua, bieu do va model vao thu muc:", OUTPUT)
print("LUU Y: Ket qua chi phuc vu nghien cuu, khong thay the chan doan y khoa.")
