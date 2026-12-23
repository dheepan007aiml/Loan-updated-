import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

BASE = ["no_of_dependents", "education", "self_employed", "income_annum", "loan_amount", "loan_term",
        "cibil_score", "residential_assets_value", "commercial_assets_value", "luxury_assets_value", "bank_asset_value"]
FEATURES = BASE + ["loan_to_income", "total_assets", "assets_to_loan"]
LABELS = {"loan_to_income": "Loan/Income ratio", "total_assets": "Total assets", "assets_to_loan": "Assets/Loan ratio",
          "cibil_score": "CIBIL score", "loan_amount": "Loan amount", "loan_term": "Loan term (yrs)",
          "income_annum": "Annual income", "no_of_dependents": "Dependents", "education": "Education",
          "self_employed": "Self-employed", "residential_assets_value": "Residential assets",
          "commercial_assets_value": "Commercial assets", "luxury_assets_value": "Luxury assets",
          "bank_asset_value": "Bank assets"}

def clean(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    return df

def encode(df):
    df = df.copy()
    df["education"] = (df["education"] == "Not Graduate").astype(int)
    df["self_employed"] = (df["self_employed"] == "Yes").astype(int)
    return df

def engineer(df):
    df = df.copy()
    df["total_assets"] = df[["residential_assets_value", "commercial_assets_value",
                             "luxury_assets_value", "bank_asset_value"]].sum(axis=1)
    df["loan_to_income"] = df["loan_amount"] / df["income_annum"].replace(0, np.nan)
    df["assets_to_loan"] = df["total_assets"] / df["loan_amount"].replace(0, np.nan)
    return df.fillna(0)[FEATURES]

def train(path="loan.csv"):
    raw = clean(pd.read_csv(path))
    y = (raw["loan_status"] == "Approved").astype(int)  # 1 = approved
    enc = encode(raw)
    X = engineer(enc)
    Xtr, Xte, ytr, yte, rtr, rte = train_test_split(X, y, raw, test_size=0.2, random_state=42, stratify=y)
    model = GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, random_state=42).fit(Xtr, ytr)
    pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
    iso = IsolationForest(contamination=0.02, random_state=42).fit(X[BASE])
    # fairness: approval-rate of model predictions on test set by group
    fair = []
    for col in ["education", "self_employed"]:
        g = pd.DataFrame({"group": rte[col].values, "pred": pred, "actual": yte.values}).groupby("group").agg(
            predicted_approval=("pred", "mean"), actual_approval=("actual", "mean"), n=("pred", "size")).reset_index()
        g.insert(0, "attribute", col); fair.append(g)
    return dict(model=model, iso=iso, medians=X.median(),
                metrics=dict(accuracy=accuracy_score(yte, pred), precision=p, recall=r, f1=f,
                             auc=roc_auc_score(yte, proba),
                             cv=cross_val_score(model, X, y, cv=5).mean()),
                cm=confusion_matrix(yte, pred),
                importance=pd.Series(model.feature_importances_, index=FEATURES).sort_values(),
                fairness=pd.concat(fair, ignore_index=True))

def make_row(d):
    """d: dict of BASE fields using UI values (education/self_employed already 0/1)."""
    return engineer(pd.DataFrame([d]))

def prob(model, row):
    return float(model.predict_proba(row)[0, 1])

def explain(model, row, medians):
    """Occlusion attribution: change in P(approve) when a feature is replaced by the dataset median."""
    base = prob(model, row); out = {}
    for f in BASE:
        r = row.copy(); r[f] = medians[f]
        r = engineer(r[BASE]) if f in BASE else r
        out[LABELS[f]] = base - prob(model, r)
    return base, pd.Series(out).sort_values()

def counterfactual(model, row, threshold=0.5):
    """Smallest single-feature change that flips a rejection to approval."""
    d = row.iloc[0][BASE].to_dict(); found = []
    def test(field, vals, fmt):
        for v in vals:
            n = dict(d); n[field] = v
            if prob(model, make_row(n)) >= threshold:
                found.append(fmt(v)); return
    test("cibil_score", range(int(d["cibil_score"]) + 10, 901, 10), lambda v: f"Raise CIBIL score to **{v}** (+{v - int(d['cibil_score'])})")
    test("loan_amount", [d["loan_amount"] * (1 - s / 100) for s in range(5, 100, 5)],
         lambda v: f"Reduce loan amount to **₹{v:,.0f}** (-{(1 - v / d['loan_amount']) * 100:.0f}%)")
    test("loan_term", range(int(d["loan_term"]) - 1, 1, -1), lambda v: f"Shorten loan term to **{v} yrs**")
    test("income_annum", [d["income_annum"] * (1 + s / 100) for s in range(10, 205, 10)],
         lambda v: f"Show annual income of **₹{v:,.0f}** (+{(v / d['income_annum'] - 1) * 100:.0f}%)")
    return found

def max_eligible(model, row, threshold=0.5):
    d = row.iloc[0][BASE].to_dict(); lo, hi = 0.0, d["loan_amount"] * 1.0
    n = dict(d); n["loan_amount"] = max(hi, 1)
    if prob(model, make_row(n)) >= threshold:  # try larger
        hi = d["income_annum"] * 10
    for _ in range(25):
        mid = (lo + hi) / 2; n["loan_amount"] = mid
        lo, hi = (mid, hi) if prob(model, make_row(n)) >= threshold else (lo, mid)
    return lo

def interest_rate(p):
    """Risk-based pricing: 8.5% for near-certain approval up to 15% at the decision boundary."""
    return None if p < 0.5 else round(8.5 + (1 - p) * 13, 2)

def emi(principal, annual_rate, years):
    r, n = annual_rate / 1200, int(years * 12)
    return principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)

def anomaly_flags(row, iso):
    flags = []
    if iso.predict(row[BASE])[0] == -1: flags.append("Profile is statistically unusual vs. historical applicants")
    r = row.iloc[0]
    if r["loan_to_income"] > 8: flags.append("Loan is more than 8x annual income")
    if r["income_annum"] < 300000 and r["loan_amount"] > 5_000_000: flags.append("Very high loan for very low income")
    if r["total_assets"] == 0: flags.append("No declared assets")
    return flags

def batch_predict(model, df):
    df = clean(df); X = engineer(encode(df))
    out = df.copy(); out["approval_probability"] = model.predict_proba(X)[:, 1].round(3)
    out["decision"] = np.where(out["approval_probability"] >= 0.5, "Approved", "Rejected")
    return out
