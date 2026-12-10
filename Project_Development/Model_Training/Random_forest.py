import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

DIR = "/mnt/user-data/uploads/"
train = pd.read_csv(DIR + "train_congestion_dataset.csv")
val   = pd.read_csv(DIR + "validation_congestion_dataset.csv")
test  = pd.read_csv(DIR + "test_congestion_dataset.csv")

AGE = ["avg_track_age_sec", "median_track_age_sec", "max_track_age_sec"]
FEATURE_SETS = {
    "vehicle_count + 3 age features": ["vehicle_count"] + AGE,
    "vehicle_count فقط": ["vehicle_count"],
}

def fit_eval(title, feats, target_fn, labels, binary=False):
    ytr, yv, yt = target_fn(train), target_fn(val), target_fn(test)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(train[feats], ytr)
    print(f"\n######## {title} ########")
    for name, d, y in [("Validation", val, yv), ("Test", test, yt)]:
        p = rf.predict(d[feats])
        extra = f"  AUC={roc_auc_score(y, rf.predict_proba(d[feats])[:,1]):.3f}" if binary else ""
        print(f"\n== {name} == Accuracy={accuracy_score(y,p):.3f}{extra}")
        print(classification_report(y, p, labels=labels, digits=3))
        print(confusion_matrix(y, p, labels=labels))
    print("\nFeature importances:", dict(zip(feats, rf.feature_importances_.round(3))))

for fname, feats in FEATURE_SETS.items():
    fit_eval(f"3 classes | {fname}", feats, lambda d: d["congestion_level"], ["Low","Medium","High"])
    fit_eval(f"زحمة (Medium+High) | {fname}", feats,
             lambda d: d["congestion_level"].isin(["Medium","High"]).astype(int), [0,1], binary=True)
    fit_eval(f"زحمة (High بس) | {fname}", feats,
             lambda d: (d["congestion_level"]=="High").astype(int), [0,1], binary=True)
