"""Linear SVM + TF-IDF spam classifier. Trains on English + Bangla data.
Drop any extra labelled CSV/XLSX into data/ and it is merged automatically."""
import json, random, re, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BASE, SEED = Path(__file__).parent, 42
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
PROMO_AS = "ham"  # telecom promotional offers: "ham" (legit marketing) or "spam"


def clean(t):
    t = str(t).translate(BN).lower()
    t = re.sub(r"https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:ly|co|com|xyz|top|link|me|info|net|org|bd|app|cc|in|is|gd)\b/?\S*", " URL ", t)
    t = re.sub(r"x{3,}", " MASK ", t)
    t = re.sub(r"\d{6,}", " LONGNUM ", t)
    t = re.sub(r"\d[\d,]*(?:\.\d+)?", " NUM ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_bn(t):
    return len(re.findall(r"[\u0980-\u09FF]", str(t))) > 0.3 * max(1, len(re.sub(r"\s", "", str(t))))


def norm_label(v):
    v = str(v).strip().lower()
    if v in ("spam", "smishing", "scam", "fraud", "phishing", "1"):
        return "spam"
    if v in ("ham", "normal", "legitimate", "not spam", "0", "non-spam", "safe"):
        return "ham"
    if v.startswith("promo"):
        return PROMO_AS
    return None


def read_any(p):
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except Exception:
            continue
    return None


def load_real():
    fr = []
    d = pd.read_csv(BASE / "data" / "spam.csv", encoding="latin-1").iloc[:, :2]
    d.columns = ["label", "text"]
    d["aug"] = False
    fr.append(d)
    for p in sorted((BASE / "data").glob("*")):
        if p.name in ("spam.csv",) or p.suffix.lower() not in (".csv", ".xlsx", ".xls"):
            continue
        df = read_any(p)
        if df is None or df.empty:
            continue
        cols = {c.lower().strip(): c for c in df.columns}
        tc = next((cols[k] for k in ("text_clean", "text", "message", "sms", "body", "content", "msg") if k in cols), None)
        lc = next((cols[k] for k in ("label", "class", "category", "type", "tag") if k in cols), None)
        if tc is None or lc is None:
            print("skipped (columns not recognised):", p.name, list(df.columns)[:6])
            continue
        x = df[[lc, tc]].copy()
        x.columns = ["label", "text"]
        x["aug"] = p.name.lower().startswith("aug_")  # aug_* files: training only, never used for testing
        print("loaded", p.name, len(x), "rows")
        fr.append(x)
    df = pd.concat(fr, ignore_index=True).dropna(subset=["label", "text"])
    df["label"] = df["label"].map(norm_label)
    df = df.dropna()
    df["text"] = df["text"].astype(str)
    df["key"] = df["text"].map(clean)
    df = df.sort_values("aug", kind="stable")
    return df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)


def synthetic(n=600, seed=7):
    """Template-generated Bangladeshi-style messages (training only, never used for testing)."""
    r = random.Random(seed)
    bn = lambda x: str(x).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
    amt = lambda: r.choice([500, 1000, 1500, 2500, 5000, 7860, 10000, 25000, 50000, 100000])
    link = lambda: r.choice(["cutt.ly/", "bit.ly/", "tinyurl.com/", "t.ly/", "is.gd/"]) + "".join(r.choices("abcdefghkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=7))
    sbn, sen = ["বিকাশ", "নগদ", "রকেট", "উপায়", "ব্যাংক", "গ্রামীণফোন", "রবি"], ["bKash", "Nagad", "Rocket", "Bank", "GP", "Robi"]
    S_BN = ["অনুগ্রহ করে {h} ঘণ্টার মধ্যে {a} টাকা তুলে নিন।! {l}", "অভিনন্দন! আপনি {a} টাকার পুরস্কার জিতেছেন। দাবি করতে ক্লিক করুন {l}",
            "আপনার {s} অ্যাকাউন্ট বন্ধ হয়ে যাবে। এখনই ভেরিফাই করুন {l}", "জরুরি! আপনার {s} একাউন্টে {a} টাকা জমা হয়েছে। ফেরত পেতে ক্লিক করুন {l}",
            "ঘরে বসে দৈনিক {a} টাকা আয় করুন। বিনিয়োগ লাগবে না। হোয়াটসঅ্যাপে যোগাযোগ করুন", "আপনার {s} পিন ও ওটিপি কোড জানান নাহলে একাউন্ট ব্লক হবে {l}",
            "বিশেষ বোনাস! {a} টাকা ফ্রি পেতে এখনই রেজিস্টার করুন {l}", "আপনি লটারিতে নির্বাচিত হয়েছেন। {a} টাকা পেতে {h} ঘণ্টার মধ্যে কল করুন",
            "আপনার কার্ড স্থগিত করা হয়েছে। তথ্য আপডেট করতে {l} এ যান", "ফ্রি রিচার্জ ও {a} টাকা বোনাস পেতে এখনই ক্লিক করুন {l}"]
    H_BN = ["তুমি কখন বাসায় ফিরবে? আমি অপেক্ষা করছি", "কাল সকাল {t}টায় ক্লাস আছে, দেরি করো না", "আপনার {s} একাউন্টে {a} টাকা ক্যাশ ইন সফল হয়েছে। ধন্যবাদ",
            "আপনার ওটিপি কোড {c}। এটি কাউকে জানাবেন না। - {s}", "মা ফোন দিতে বলেছে, সময় পেলে কল করো", "ভাইয়া, রুটিনটা পাঠিয়ে দাও প্লিজ",
            "আজকের মিটিং বিকেল {t}টায়। সবাই সময়মতো এসো", "আপনার {a} টাকা সেন্ড মানি সফল হয়েছে। ট্রানজেকশন আইডি {c}",
            "পরীক্ষার ফলাফল প্রকাশিত হয়েছে। বিস্তারিত নোটিশ বোর্ডে দেখুন", "শুভ জন্মদিন! আল্লাহ তোমাকে সুস্থ রাখুন"]
    S_EN = ["Dear customer, your {s2} account will be suspended. Verify now {l}", "Hi, earn {a} taka daily from home. No investment needed. WhatsApp us",
            "Congratulations! You won {a} taka. Claim within {h} hours {l}", "Your account needs update. Click {l} and enter your PIN",
            "Free {a} taka bonus! Register now {l}", "URGENT: your SIM will be blocked. Call now to verify your NID {l}"]
    H_EN = ["Your OTP is {c}. Do not share it with anyone. - {s2}", "You have received {a} taka from a friend. TrxID {c}", "Hey, are you coming to class tomorrow?",
            "Your cash in of {a} taka was successful. Thank you", "Will reach home by {t}, keep some dinner for me", "Your package has been delivered. Thank you for shopping with us!"]

    def fill(t, bangla):
        a, h, tt, c = amt(), r.choice([2, 3, 6, 12, 24, 48]), r.choice([8, 9, 10, 11]), "".join(r.choices("0123456789", k=6))
        a = f"{a:,}" + r.choice([".00", ""])
        f = lambda x: bn(x) if bangla else str(x)
        return t.format(a=f(a), h=f(h), t=f(tt), c=f(c), l=link(), s=r.choice(sbn), s2=r.choice(sen))

    rows = []
    for _ in range(n):
        rows.append(("spam", fill(r.choice(S_BN), True)))
        rows.append(("ham", fill(r.choice(H_BN), True)))
    for _ in range(n // 3):
        rows.append(("spam", fill(r.choice(S_EN), False)))
        rows.append(("ham", fill(r.choice(H_EN), False)))
    return pd.DataFrame(rows, columns=["label", "text"]).drop_duplicates("text")


def build():
    feats = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), sublinear_tf=True, max_features=60000)),
        ("char", TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=80000))])
    return Pipeline([("tfidf", feats), ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3))])


def run(extra=None):
    real = load_real()
    if extra is not None and len(extra):
        e = extra[["label", "text"]].copy()
        e["label"] = e["label"].map(norm_label)
        e["aug"] = False
        real = pd.concat([real, e.dropna()], ignore_index=True).drop_duplicates("text")
    real["bn"] = real["text"].map(is_bn)
    aug = real[real["aug"]]
    core = real[~real["aug"]].reset_index(drop=True)
    syn = synthetic()
    y = (core["label"] == "spam").astype(int).values
    tr, te = train_test_split(np.arange(len(core)), test_size=0.2, stratify=y, random_state=SEED)
    train_df = pd.concat([core.iloc[tr][["label", "text"]], aug[["label", "text"]], syn], ignore_index=True)
    model = build().fit(train_df["text"].values, (train_df["label"] == "spam").astype(int).values)
    pred = model.predict(core.iloc[te]["text"].values)
    yt, bn_te = y[te], core.iloc[te]["bn"].values
    rep = {"overall": classification_report(yt, pred, target_names=["ham", "spam"], output_dict=True)}
    print("=== OVERALL (real held-out messages) ===")
    print(classification_report(yt, pred, target_names=["ham", "spam"]))
    for name, m in (("english", ~bn_te), ("bangla", bn_te)):
        if m.sum() >= 20 and len(set(yt[m])) == 2:
            print(f"=== {name.upper()} ({m.sum()} test messages) ===")
            print(classification_report(yt[m], pred[m], target_names=["ham", "spam"]))
            rep[name] = classification_report(yt[m], pred[m], target_names=["ham", "spam"], output_dict=True)
        else:
            print(f"=== {name.upper()}: only {int(m.sum())} test messages, too few for a reliable report ===")
    full = pd.concat([core[["label", "text"]], aug[["label", "text"]], syn], ignore_index=True)
    final = build().fit(full["text"].values, (full["label"] == "spam").astype(int).values)
    (BASE / "model").mkdir(exist_ok=True)
    joblib.dump(final, BASE / "model" / "model.joblib")
    (BASE / "model" / "metrics.json").write_text(json.dumps({"n_real": int(len(core)), "n_bangla_real": int(core["bn"].sum()), "n_aug": int(len(aug)), "n_synthetic": int(len(syn)),
                                                            "report": rep, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=1))
    print("model saved | real:", len(core), "| bangla real:", int(core["bn"].sum()), "| aug-only:", len(aug), "| synthetic:", len(syn))


if __name__ == "__main__":
    import train as _t
    _t.run()
