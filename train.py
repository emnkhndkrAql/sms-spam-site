"""ExtraTreesClassifier + TF-IDF (same as the reference site)."""
import json, re, time
from pathlib import Path
import joblib, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

BASE = Path(__file__).parent


def clean(t):
    t = str(t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " URL ", t)
    t = re.sub(r"\d{5,}", " LONGNUM ", t)
    return re.sub(r"\s+", " ", t).strip()


def build():
    return Pipeline([("tfidf", FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), sublinear_tf=True, max_features=20000)),
        ("char", TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, max_features=20000))])),
        ("clf", ExtraTreesClassifier(n_estimators=100, class_weight="balanced", n_jobs=1, random_state=42))])


def run():
    fr = []
    d = pd.read_csv(BASE / "data" / "spam.csv", encoding="latin-1").iloc[:, :2]
    d.columns = ["label", "text"]
    fr.append(d)
    if (BASE / "data" / "bangla_seed.csv").exists():
        fr.append(pd.read_csv(BASE / "data" / "bangla_seed.csv"))
    df = pd.concat(fr, ignore_index=True).dropna().drop_duplicates(subset="text")
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])]
    X, y = df["text"].values, (df["label"] == "spam").astype(int).values
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    print(classification_report(yb, build().fit(Xa, ya).predict(Xb), target_names=["ham", "spam"]))
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump(build().fit(X, y), BASE / "model" / "model.joblib")
    print("model saved", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    import train as _t
    _t.run()
